"""Balanced truncation of a linear system that is known only from noisy data
(Burohman, Besselink, Scherpen, Camlibel 2023).

The real system is linear, in discrete time, with unknown matrices:

.. math::

   x^+ = A x + B u + w, \\qquad y = C x + D u + z .

Inputs, states and outputs were recorded, and the noise :math:`(w, z)` *of the recording* is
bounded as a whole. All systems that could have produced the data form a set (an ellipsoid of
matrices). The method

1. looks for one pair of Gramians that is valid for **every** system of the set
   (:func:`common_gramians`);
2. balances and truncates with it. The projection of the whole set is again such a set, of the
   reduced dimension (:meth:`ConsistentLinearSystems.project`), and all its members are stable;
3. bounds the distance between a chosen reduced model and the unknown real system
   (:meth:`DataBalancedTruncation.error_bound`), or between any two members
   (:meth:`DataBalancedTruncation.uniform_error_bound`), in the :math:`H_\\infty` norm.

Source: `burohman2023data`, read as arXiv:2109.11685v2 (theorem numbers of that version; the
printed journal version could not be opened). Theory register: R-0170.

What ddma adds (elementary, written out in R-0170):

- the semidefinite programs only propose Gramians and storage matrices. The statements are then
  checked by eigenvalues, for all systems of the set;
- the "only if" of the source's Theorem 3 and Proposition 3 is false (R-0170, item 5): the bounds
  are right, but they can be far from the smallest ones;
- bounds of the output error at each step and at all times
  (:meth:`DataBalancedTruncation.output_error_range`,
  :meth:`DataBalancedTruncation.peak_error_bound`), for inputs and initial states in boxes. The
  :math:`H_\\infty` norm says nothing about single times or about initial states. With them the
  reduced model is an approximate bisimulation of the real system (R-0030) and can be used to plan
  inputs (:class:`ReducedPlanController`).

Rounding is not certified.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..core.geometry.sets import Box
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, ErrorBound, Guarantee, RelationHolds
from ..core.relation.relations import Distance, Precision, Relation, SameInput
from ..core.system.statespace import LinearSystem
from ..core.system.systems import UnknownSystem
from ..core.system.timedomain import DiscreteTime
from ..numerics.certificates import CertificateError, sdp_available
from .data_reduced_models import ConsistentSystems, _golden, _root, _solve
from .reduction import (
    BalancedTruncation,
    BoxImage,
    _check_plain,
    error_range,
    peak_error_bound,
)

__all__ = [
    "ConsistentLinearSystems",
    "consistent_linear_systems",
    "common_gramians",
    "DataBalancedTruncation",
    "data_balanced_truncation",
    "OutputErrorBound",
    "ReducedPlanController",
]

SOURCE = "burohman2023data"

#: relative allowance for rounding in the output error bounds
PAD = 1e-9
#: room left in the semidefinite programs, so that the eigenvalue checks succeed
ROOM = 1e-6
#: relative size of the rounding errors that exact data and exact members may show
ROUND = 1e-12


def _sym(X) -> np.ndarray:
    return 0.5 * (X + X.T)


def _top(X) -> float:
    return float(np.linalg.eigvalsh(_sym(X))[-1]) if np.size(X) else 0.0


def _factor(X) -> np.ndarray:
    """``L`` with ``L L^T = X`` for a positive semidefinite ``X`` (negative rounding clipped).
    The rows are scaled first, so entries of very different units keep their digits."""
    k = np.sqrt(np.maximum(np.diag(X), 0.0))
    k = np.where(k > 0, k, 1.0)
    w, V = np.linalg.eigh(_sym(X) / np.outer(k, k))
    return k[:, None] * V * np.sqrt(np.maximum(w, 0.0))


def _whiten(X):
    """``(L, T)`` with ``L L^T = X`` and ``T = L^{-T}``, so ``T^T X T = I``, scaled as in
    :func:`_factor`; None when ``X`` is not positive definite."""
    k = np.sqrt(np.maximum(np.diag(X), 0.0))
    if not (np.all(np.isfinite(X)) and np.all(k > 0)):
        return None
    w, V = np.linalg.eigh(_sym(X) / np.outer(k, k))
    return (k[:, None] * V * np.sqrt(w), V / k[:, None] / np.sqrt(w)) if w[0] > 0 else None


def _within(gap, G, terms, tol: float = 1e-9) -> bool:
    """:math:`g g^\\top \\preceq (1 + 2 t) G` for ``g = gap``, ``t = tol``, up to rounding: the
    rows of ``gap`` come from sums of the sizes ``terms`` and may be off by :math:`d` with
    :math:`|d_i| \\le` 2e-15 ``terms_i``. If :math:`a a^\\top \\preceq G`, then
    :math:`(a + d)(a + d)^\\top \\preceq (1 + 2t) G + (1 + 1/(2t))\\, d d^\\top`, and
    :math:`d d^\\top \\preceq k\\, \\mathrm{diag}(|d_i|^2)` for :math:`k` rows."""
    t = 2.0 * tol
    off = np.sqrt(len(G) * (1.0 + 1.0 / t)) * 2e-15 * terms
    s = np.hypot(np.sqrt(np.maximum(np.diag(G), 0.0)), off)
    live = s > 0
    if np.any(gap[~live]):
        return False
    if not live.any():
        return True
    s, off = s[live], off[live]
    with np.errstate(over="ignore", invalid="ignore"):
        a = gap[live] / s[:, None]
        square = a @ a.T
    if not np.all(np.isfinite(square)):
        return False
    room = (1.0 + t) * (G[np.ix_(live, live)] / s[:, None] / s) + np.diag((off / s) ** 2)
    return _top(square - room) <= 1e-14


def _is_psd(X) -> bool:
    """Finite, symmetric and positive semidefinite up to rounding, each row in its own size."""
    k = np.sqrt(np.maximum(np.diag(X), 0.0))
    live = np.outer(k, k) > 0
    if not np.all(np.isfinite(X)) or np.any(np.diag(X) < 0) or np.any(X[~live]):
        return False
    E = np.where(live, X, 0.0) / np.where(live, np.outer(k, k), 1.0)
    return np.allclose(E, E.T) and np.linalg.eigvalsh(E)[0] > -1e-12


def _whole(k: int) -> Box:
    return Box(np.full(k, -np.inf), np.full(k, np.inf))


# ------------------------------------------------------------------- systems consistent with data


@dataclass(frozen=True, eq=False)
class ConsistentLinearSystems:
    """All systems :math:`S = \\begin{bmatrix} A & B \\\\ C & D \\end{bmatrix}` that explain the
    data (the source's :math:`\\Sigma`, eq. (8)), as an ellipsoid of matrices

    .. math::

       \\{ S : (S - \\hat S)\\, F^{-1} (S - \\hat S)^\\top \\preceq G \\}
       = \\{ \\hat S + G^{1/2} \\Delta F^{1/2} : \\|\\Delta\\| \\le 1 \\} .

    - ``matrices``: :math:`\\hat S` (``center``), :math:`G` (``slack``), :math:`F` (``F``, kept as
      ``F_root``);
    - ``n``, ``m``, ``p``: numbers of states, inputs and outputs;
    - ``sizes``: typical sizes of the recorded states, used only to scale the programs."""

    matrices: ConsistentSystems
    n: int
    m: int
    p: int
    sizes: np.ndarray

    @property
    def F_root(self) -> np.ndarray:
        """A square matrix :math:`E` with :math:`E^\\top E = F`. It comes from the recording
        directly (QR), so it keeps its digits when the units of states and inputs are far apart or
        when they are nearly dependent. For exact data it still describes the recording."""
        return self.matrices.gram_factor

    @property
    def center(self) -> np.ndarray:
        """:math:`\\hat S`, shape (n + p, n + m)."""
        return self.matrices.center

    @property
    def G(self) -> np.ndarray:
        """The row factor, shape (n + p, n + p)."""
        return self.matrices.slack

    @property
    def F(self) -> np.ndarray:
        """The column factor, shape (n + m, n + m); 0 for exact data."""
        F = self.matrices.gram_inv
        return np.zeros_like(F) if self.matrices.exact else F

    @property
    def E(self) -> np.ndarray:
        """``F_root``, 0 for exact data: :math:`|E v|` is the load :math:`|F^{1/2} v|`."""
        return np.zeros_like(self.F_root) if self.matrices.exact else self.F_root

    def split(self, S) -> tuple:
        """:math:`(A, B, C, D)` of a matrix :math:`S`."""
        n = self.n
        return S[:n, :n], S[:n, n:], S[n:, :n], S[n:, n:]

    def contains(self, S, tol: float = 1e-9) -> bool:
        """True when :math:`S` explains the data. Allowed on top of the noise bound are the
        relative error ``tol`` of the noise bound, and rounding (exact data: 1e-12 of the size of
        the terms that a row of :math:`S` adds up)."""
        import scipy.linalg as la

        S = np.asarray(S, float)
        if S.shape != self.center.shape:
            raise ValueError(f"S must have shape {self.center.shape}")
        if not np.all(np.isfinite(S)):
            return False
        # (S - center) F^-1 (S - center)^T = gap gap^T
        gap = la.solve_triangular(self.F_root, (S - self.center).T, trans="T").T
        recorded = np.linalg.norm(la.solve_triangular(self.F_root, np.eye(S.shape[1])), axis=1)
        terms = np.maximum(np.abs(S), np.abs(self.center)) @ recorded
        if self.matrices.exact:
            return bool(np.all(np.linalg.norm(gap, axis=1) <= ROUND * terms))
        return _within(gap, self.G, terms, tol)

    def member(self, Delta) -> np.ndarray:
        """The member :math:`\\hat S + L \\Delta E` with :math:`L L^\\top = G`,
        :math:`E^\\top E = F` (needs :math:`\\|\\Delta\\| \\le 1`). It differs from
        :math:`\\hat S + G^{1/2} \\Delta F^{1/2}` by a rotation of :math:`\\Delta`."""
        Delta = np.asarray(Delta, float)
        if np.linalg.norm(Delta, 2) > 1 + 1e-12:
            raise ValueError("Delta must have norm at most 1")
        return self.center + _factor(self.G) @ Delta @ self.E

    def sample(self, rng, k: int = 1) -> np.ndarray:
        """``k`` members on the boundary (random orthogonal directions), shape (k, n + p, n + m)."""
        out = []
        for _ in range(k):
            U, _, Vt = np.linalg.svd(rng.normal(size=self.center.shape), full_matrices=False)
            out.append(self.member(U @ Vt))
        return np.array(out)

    def project(self, W, V) -> ConsistentLinearSystems:
        """The set :math:`\\{(W^\\top A V, W^\\top B, C V, D)\\}` over all members, again of this
        form (Theorem 1 of the source). ``W``, ``V``: (n, r) with :math:`W^\\top V = I`."""
        W, V = np.asarray(W, float), np.asarray(V, float)
        r = W.shape[1]
        if W.shape != (self.n, r) or V.shape != W.shape:
            raise ValueError(f"W and V must both have shape ({self.n}, r)")
        if not np.allclose(W.T @ V, np.eye(r), atol=1e-6):
            raise ValueError("W^T V must be the identity")
        L, R = _with_identity(W, self.p), _with_identity(V, self.m)
        c = ConsistentSystems(
            L.T @ self.center @ R,
            _sym(L.T @ self.G @ L),
            _upper(self.F_root @ R),
            self.matrices.exact,
        )
        return ConsistentLinearSystems(c, r, self.m, self.p, np.ones(r))


def _upper(M) -> np.ndarray:
    """The upper triangular ``R`` with ``R^T R = M^T M``."""
    return np.linalg.qr(M, mode="r")


def _with_identity(W, k: int) -> np.ndarray:
    n, r = W.shape
    out = np.zeros((n + k, r + k))
    out[:n, :r] = W
    out[n:, r:] = np.eye(k)
    return out


def consistent_linear_systems(
    states, inputs, successors, outputs, *, noise_energy=None, noise_model=None
) -> ConsistentLinearSystems:
    """The systems that could have produced the recorded data.

    Parameters
    ----------
    states, inputs, successors, outputs : arrays with one row per sample: :math:`x_k`,
        :math:`u_k`, :math:`x_{k+1}`, :math:`y_k`. The samples may come from several runs.
    noise_energy : bound of the noise of the whole recording: a matrix :math:`\\Phi_{11}` with
        :math:`\\sum_k e_k e_k^\\top \\preceq \\Phi_{11}`, :math:`e_k = (w_k, z_k)`, or a number
        :math:`\\varphi` for :math:`\\varphi I`. If each sample obeys :math:`|e_k| \\le
        \\varepsilon`, take :math:`T \\varepsilon^2` for :math:`T` samples. 0: exact data, up to
        rounding (1e-12). An error of that size is not noticed and not covered by the bounds, and it
        is amplified when the states and inputs are nearly dependent. Data rounded to fewer digits
        need a small bound.
    noise_model : ``(Phi11, Phi12, Phi22)``, the source's general form (7), instead of
        ``noise_energy``; :math:`\\Phi_{22}` must be negative definite.

    Raises ValueError when the inputs and states are not linearly independent over the samples
    (condition (i) of the source's Theorem 2), or when no system explains the data."""
    X, U, X1, Y = (
        np.atleast_2d(np.asarray(a, float)) for a in (states, inputs, successors, outputs)
    )
    T, n = X.shape
    if not (U.shape[0] == X1.shape[0] == Y.shape[0] == T and X1.shape == X.shape):
        raise ValueError("states, inputs, successors and outputs need one row per sample")
    if not all(np.all(np.isfinite(a)) for a in (X, U, X1, Y)):
        raise ValueError("the data must be finite")
    m, p = U.shape[1], Y.shape[1]
    lost = 0.0  # sizes of the terms that cancel when a general noise model is rewritten
    H, Z = np.hstack([X, U]).T, np.hstack([X1, Y]).T
    if (noise_energy is None) == (noise_model is None):
        raise ValueError("give either noise_energy or noise_model")
    if noise_model is None:
        Phi = np.asarray(noise_energy, float)
        Phi = Phi * np.eye(n + p) if Phi.ndim == 0 else Phi
        if Phi.shape != (n + p, n + p) or not np.allclose(Phi, Phi.T):
            raise ValueError(
                f"noise_energy must be a number or a symmetric ({n + p}, {n + p}) matrix"
            )
    else:
        P11, P12, P22 = (np.asarray(a, float) for a in noise_model)
        if P11.shape != (n + p, n + p) or P12.shape != (n + p, T) or P22.shape != (T, T):
            raise ValueError("noise_model must have blocks (n+p, n+p), (n+p, T), (T, T)")
        if not np.linalg.eigvalsh(_sym(P22))[-1] < 0:
            raise ValueError("Phi22 must be negative definite (Lemma 1 of the source)")
        # (E - E0)(-Phi22)(E - E0)^T <= Phi11 - Phi12 Phi22^-1 Phi12^T with E0 = -Phi12 Phi22^-1
        E0 = -np.linalg.solve(_sym(P22), P12.T).T
        Phi = _sym(P11 + E0 @ P12.T)
        R = _root(-P22)
        lost = np.linalg.norm((np.abs(Z) + np.abs(E0)) @ np.abs(R), axis=1)
        H, Z = H @ R, (Z - E0) @ R
    if not _is_psd(Phi):
        raise ValueError("the noise bound must be positive semidefinite and finite")
    sizes = np.sqrt(np.mean(X**2, axis=0))
    c = _ellipsoid(H, Z, Phi, lost)
    return ConsistentLinearSystems(c, n, m, p, sizes)


def _ellipsoid(H, Z, Phi, lost=0.0) -> ConsistentSystems:
    """:func:`~ddma.methods.data_reduced_models.consistent_systems` for :math:`Z = S H + E`.
    Written with a QR factor of ``H`` and refinement, and with every row judged in its
    own size, so that nearly dependent recordings and very different units keep their digits.
    ``lost``: sizes of terms that cancelled in the rows of ``Z`` before."""
    rows = np.maximum(np.linalg.norm(H, axis=1), 1e-300)
    s = np.linalg.svd(H / rows[:, None], compute_uv=False)
    if H.shape[1] < H.shape[0] or s[-1] <= 1e-10 * s[0]:
        raise ValueError(
            "the recorded inputs and states are not linearly independent: collect richer data "
            "(condition (i) of Theorem 2 of burohman2023data)"
        )
    E = _inverse_root(H)  # H H^T = (E^T E)^-1, the rows of E H are orthonormal
    center = np.zeros((len(Z), len(H)))
    for _ in range(4):  # least squares, then refined: each pass removes rounding of the last one
        center = center + ((Z - center @ H) @ (E @ H).T) @ E
    res = Z - center @ H
    terms = np.abs(center) @ np.linalg.norm(H, axis=1) + lost
    if not np.any(Phi):
        if np.any(np.linalg.norm(res, axis=1) > ROUND * terms):
            raise ValueError("the data do not fit the model exactly: give a noise bound")
        return ConsistentSystems(center, np.zeros_like(Phi), E, True)
    if not _within(res, Phi, terms):
        raise ValueError(
            "no system explains the data with this noise bound: it is too small. A row with the "
            "bound 0 must be exact up to rounding; data written with fewer digits need a small one"
        )
    # rounding: enlarge the set, never shrink it
    slack = _sym(Phi - res @ res.T) + np.diag((ROUND * terms) ** 2)
    size = np.sqrt(np.maximum(np.diag(slack), (ROUND * terms) ** 2))
    size = np.where(size > 0, size, 1.0)
    low = np.linalg.eigvalsh(slack / size[:, None] / size)[0]
    if low < 0:
        slack = slack - low * np.diag(size**2)
    return ConsistentSystems(center, slack, E, False)


def _inverse_root(H) -> np.ndarray:
    """The upper triangular ``E`` with ``E^T E = (H H^T)^{-1}``."""
    import scipy.linalg as la

    # H H^T = R^T R with R lower triangular: QR of the rows in reverse order
    R = np.linalg.qr(H[::-1].T, mode="r")[::-1, ::-1]
    return la.solve_triangular(R, np.eye(len(R)), lower=True).T


# --------------------------------------------------------------------------- common Gramians


def _gramian_margin(P, S, G, F, q: int) -> float:
    """A lower bound (tight up to the line search) of the smallest eigenvalue of
    :math:`I - P^{-1/2} S\\, \\mathrm{diag}(P, I_q) S^\\top P^{-1/2}` over all
    :math:`S = \\hat S + G^{1/2} \\Delta F^{1/2}`; positive: ``P`` is a Gramian of every system
    (R-0170, item 3)."""
    n = P.shape[0]
    white = _whiten(P)
    if white is None:
        return -np.inf
    N = np.zeros((n + q, n + q))  # N N^T = diag(P, I)
    N[:n, :n], T = white  # T^T P T = I
    N[n:, n:] = np.eye(q)
    M, D, E = T.T @ S @ N, T.T @ G @ T, _sym(N.T @ F @ N)
    e, Q = np.linalg.eigh(E)
    e, MQ = np.maximum(e, 0.0), M @ Q
    if e[-1] <= 0 or _top(D) <= 0:
        return 1.0 - _top(M @ M.T)

    def f(s):
        t = e[-1] * (1.0 + np.exp(s))
        return _top(t * D + (MQ / (1.0 - e / t)) @ MQ.T) - 1.0

    return -_golden(f, -25.0, 25.0, 80)[1]


def _state_units(S, G, F, sizes) -> np.ndarray:
    """Units of the states in which the centre's Gramian has ones on its diagonal (``sizes``
    when the centre is not stable)."""
    import scipy.linalg as la

    n = S.shape[0]
    S, G = S / sizes[:, None], G / np.outer(sizes, sizes)
    A, B = S[:, :n] * sizes, S[:, n:]
    if np.max(np.abs(np.linalg.eigvals(A))) >= 1:
        return sizes
    P = la.solve_discrete_lyapunov(A, B @ B.T + G * max(_top(F[n:, n:]), 0.0))
    d = np.sqrt(np.maximum(np.diag(P), 0.0))
    return sizes * np.maximum(d, 1e-3 * np.max(d)) if np.max(d) > 0 else sizes


def _propose_gramian(S, G, F, q: int, sizes):
    """The matrix P of least trace from the semidefinite program (LMI (14) of the source, with a
    little room, so that P stays regular when a state cannot be reached)."""
    import cvxpy as cp

    n = S.shape[0]
    k = n + q
    sizes = _state_units(S, G, F, sizes)
    scale = np.concatenate([sizes, np.ones(q)])
    S, F = S * scale / sizes[:, None], F * np.outer(scale, scale)
    G = G / np.outer(sizes, sizes)
    g, f = max(_top(G), 1e-300), max(_top(F), 1e-300)
    # the unknown multiplier in units where both of its places have the same size
    unit = np.sqrt(f / g)
    P, t = cp.Variable((n, n), symmetric=True), cp.Variable(nonneg=True)
    M = cp.bmat([[P, np.zeros((n, q))], [np.zeros((q, n)), np.eye(q)]])
    SM = S @ M
    if g <= 1e-300 or f <= 1e-300:
        lmi = cp.bmat([[(1 - ROOM) * P - ROOM * np.eye(n), SM], [SM.T, M]])
    else:
        J, Z = _root(F / unit), np.zeros((n, k))
        lmi = cp.bmat(
            [
                [(1 - ROOM) * P - ROOM * np.eye(n) - t * (G * unit), SM, Z],
                [SM.T, M, M @ J],
                [Z.T, J @ M, t * np.eye(k)],
            ]
        )
    cost = cp.sum(cp.multiply(sizes**2 / np.max(sizes**2), cp.diag(P)))
    if not _solve(cp.Problem(cp.Minimize(cost), [lmi >> 0])) or P.value is None:
        return None
    return _sym(P.value) * np.outer(sizes, sizes)


def _loop_size(A, G, F) -> float:
    """The largest :math:`\\|F^{1/2} (z I - A)^{-1} G^{1/2}\\|` over a grid of :math:`|z| = 1` (inf
    when ``A`` is not stable). At 1 or more no common Gramian exists (R-0170, item 3)."""
    if np.max(np.abs(np.linalg.eigvals(A))) >= 1:
        return np.inf
    z = np.exp(1j * np.linspace(0, np.pi, 2001))[:, None, None]
    n = A.shape[0]
    try:
        X = np.linalg.solve(z * np.eye(n) - A, np.broadcast_to(_factor(G) + 0j, (len(z), n, n)))
    except np.linalg.LinAlgError:  # an eigenvalue on the unit circle up to rounding
        return np.nan
    return float(np.linalg.norm(_factor(F).T @ X, 2, axis=(1, 2)).max())


def _common(S, G, F, q, sizes, what: str) -> np.ndarray:
    P = _propose_gramian(S, G, F, q, sizes)
    if P is not None:
        # a larger multiple of a Gramian is a Gramian too: undoes a small error of the solver
        for grow in (0.0, 1e-8, 1e-6, 1e-4):
            if _gramian_margin((1 + grow) * P, S, G, F, q) > 0:
                return (1 + grow) * P
    n = S.shape[0]
    d = np.outer(sizes, sizes)
    size = _loop_size(S[:, :n] * sizes / sizes[:, None], G / d, F[:n, :n] * d)
    if np.isinf(size):
        raise CertificateError(
            f"no common {what} Gramian exists: the system that fits the data best is not stable. "
            "The method needs a stable system"
        )
    if size >= 1:
        raise CertificateError(
            f"no common {what} Gramian exists, the data are not informative for balancing "
            f"(Theorem 2 of burohman2023data; loop size {size:.3g}, below 1 is needed). Collect "
            "richer data or data with less noise"
        )
    raise CertificateError(
        f"the solver found no common {what} Gramian, although one may exist (loop size {size:.3g})"
    )


def common_gramians(data: ConsistentLinearSystems) -> tuple:
    """:math:`(P, Q)` with :math:`A P A^\\top - P + B B^\\top \\prec 0` and
    :math:`A^\\top Q A - Q + C^\\top C \\prec 0` for **every** system of the set
    (`burohman2023data`, Definition 1 and Theorem 2), of least trace (Remark 2 there). Both
    inequalities are checked by eigenvalues. Raises
    :class:`~ddma.numerics.certificates.CertificateError` when none is found."""
    if not sdp_available():
        raise ImportError("common_gramians needs CVXPY: pip install ddma[sdp]")
    n = data.n
    S, G, F = data.center, data.G, data.F
    d = data.sizes
    P = _common(S[:n], G[:n, :n], F, data.m, d, "controllability")
    # the transposed systems: rows and columns, and so G and F, change places
    Q = _common(S[:, :n].T, F[:n, :n], G, data.p, 1.0 / d, "observability")
    return P, Q


# ----------------------------------------------------------------------- bounds of the H-inf norm


def _error_rows(full, red, n, r, m, p):
    """The error system :math:`y - \\hat y` with state :math:`(x, \\hat x)` as one matrix."""
    (A, B, C, D), (Ar, Br, Cr, Dr) = full, red
    return np.block([[A, np.zeros((n, r)), B], [np.zeros((r, n)), Ar, Br], [C, -Cr, D - Dr]])


class _GainProgram:
    """Storage matrix :math:`K` of the error system with
    :math:`|\\xi^+|_{K^{-1}}^2 + |\\eta|^2 / \\gamma^2 \\le a |\\xi|_{K^{-1}}^2 + b |v|^2`,
    :math:`\\eta = y - \\hat y`, with the matrices of the full system (and those of the reduced
    one, if ``reduced_set`` is given) anywhere in their sets (R-0170, items 4 and 6).

    ``weights`` :math:`(a, b) = (1, 1)`: the bounded real lemma. :math:`(\\lambda, 1 - \\lambda)`: a
    bound at all times for :math:`|v| \\le 1`. The input is ``u = scale v``; ``push`` (columns)
    adds a known way in for a disturbance; ``starts``: a matrix that :math:`K` must exceed.
    ``units``: rough sizes ``(k, g)`` of :math:`K` and :math:`\\gamma`; :meth:`propose` and
    :meth:`gain` work with ``K / k`` and ``gamma / g``."""

    def __init__(
        self,
        data,
        red,
        reduced_set=None,
        weights=(1.0, 1.0),
        scale=None,
        push=None,
        starts=None,
        units=(1.0, 1.0),
    ):
        self.units = k_size, g_size = units
        starts = None if starts is None else starts / k_size
        n, m, p, r = data.n, data.m, data.p, red.shape[1] - data.m
        self.n, self.p, self.r, self.weights, self.starts = n, p, r, weights, starts
        parts = red[:r, :r], red[:r, r:], red[r:, :r], red[r:, r:]
        self.M = _error_rows(data.split(data.center), parts, n, r, m, p)
        row, col = np.eye(n + r + p), np.eye(n + r + m)
        keep = np.r_[0:n, n + r : n + r + p]
        self.rows = [_sym(row[:, keep] @ data.G @ row[:, keep].T)]
        keep = np.r_[0:n, n + r : n + r + m]
        self.cols = [col[:, keep] @ data.E.T]  # C C^T = F
        if reduced_set is not None:
            J = row[:, n:].copy()
            J[n + r :, r:] *= -1.0  # the reduced output enters with a minus sign
            self.rows.append(_sym(J @ reduced_set.G @ J.T))
            self.cols.append(col[:, n:] @ reduced_set.E.T)
        width = np.concatenate([np.ones(n + r), np.ones(m) if scale is None else scale])
        self.M, self.cols = self.M * width, [width[:, None] * c for c in self.cols]
        if push is not None:
            q = push.shape[1]
            self.M = np.hstack([self.M, np.vstack([push, np.zeros((r + p, q))])])
            self.cols = [np.vstack([c, np.zeros((q, c.shape[1]))]) for c in self.cols]
        self.m = self.M.shape[1] - n - r  # all inputs, disturbances included
        left = np.r_[np.full(n + r, k_size**-0.5), np.full(p, 1.0 / g_size)]
        right = np.r_[np.full(n + r, k_size**0.5), np.ones(self.m)]
        self.M = left[:, None] * self.M * right
        self.rows = [np.outer(left, left) * a for a in self.rows]
        self.cols = [right[:, None] * b for b in self.cols]
        live = [i for i, (a, b) in enumerate(zip(self.rows, self.cols)) if a.any() and b.any()]
        self.rows, self.cols = [self.rows[i] for i in live], [self.cols[i] for i in live]

    def propose(self):
        """``(K, multipliers)`` from the semidefinite program, or None."""
        import cvxpy as cp

        a, k, p, m = self.n + self.r + self.p, self.n + self.r, self.p, self.m
        units = [np.sqrt(_top(c @ c.T) / _top(g)) for g, c in zip(self.rows, self.cols)]
        K, g = cp.Variable((k, k), symmetric=True), cp.Variable()
        N = cp.bmat([[(1 - ROOM) * K, np.zeros((k, p))], [np.zeros((p, k)), g * np.eye(p)]])
        a_, b_ = self.weights
        In = cp.bmat([[K / a_, np.zeros((k, m))], [np.zeros((m, k)), np.eye(m) / b_]])
        mult = [cp.Variable(nonneg=True) for _ in units]
        for t, u, G in zip(mult, units, self.rows):
            N = N - t * (u * G)
        cols = [c / np.sqrt(u) for c, u in zip(self.cols, units)]
        grid = [[N, self.M @ In] + [np.zeros((a, c.shape[1])) for c in cols]]
        grid.append([In @ self.M.T, (1 - ROOM) * In] + [In @ c for c in cols])
        for i, c in enumerate(cols):
            row = [np.zeros((c.shape[1], a)), c.T @ In]
            for j, d in enumerate(cols):
                row.append(
                    (1 - ROOM) * mult[i] * np.eye(c.shape[1])
                    if i == j
                    else np.zeros((c.shape[1], d.shape[1]))
                )
            grid.append(row)
        cons = [cp.bmat(grid) >> 0]
        if self.starts is not None:
            cons.append(K >> self.starts)
        if not _solve(cp.Problem(cp.Minimize(g), cons)) or K.value is None:
            return None
        return _sym(K.value), [float(t.value) * u for t, u in zip(mult, units)]

    def gain(self, K, mult) -> float:
        """The smallest :math:`\\gamma` that eigenvalues confirm for this storage matrix and
        these multipliers (inf: none)."""
        k, m = self.n + self.r, self.m
        w, V = np.linalg.eigh(K)
        if w[0] <= 0 or any(t <= 0 for t in mult):
            return np.inf
        R = np.zeros((k + m, k + m))
        R[:k, :k] = V * np.sqrt(w / self.weights[0])
        R[k:, k:] = np.eye(m) / np.sqrt(self.weights[1])
        with np.errstate(over="ignore", invalid="ignore"):
            loads = [(R.T @ c) @ (R.T @ c).T / t for t, c in zip(mult, self.cols)]
            rest = np.eye(k + m) - sum(loads)
        if not np.all(np.isfinite(rest)):  # a multiplier that is 0 up to rounding
            return np.inf
        e, Q = np.linalg.eigh(_sym(np.atleast_2d(rest)))
        if e[0] <= 0:
            return np.inf
        L = self.M @ R @ Q / np.sqrt(e)
        T = L @ L.T + sum(t * G for t, G in zip(mult, self.rows))
        if not np.all(np.isfinite(T)):
            return np.inf
        Tw = V / np.sqrt(w)
        gap = _sym(np.eye(k) - Tw.T @ T[:k, :k] @ Tw)
        e, Q = np.linalg.eigh(gap)
        # an entry of K has a rounding error of about eps |K|, which Tw divides by w[0]: a nearly
        # singular K confirms only what is left after this error
        e = e - 8 * k * np.finfo(float).eps * w[-1] / w[0]
        if e[0] <= 1e-12:
            return np.inf
        X = (Q / np.sqrt(e)).T @ Tw.T @ T[:k, k:]
        return float(np.sqrt(max(_top(T[k:, k:] + X.T @ X), 0.0)))

    def _decaying(self):
        """The solution of :math:`X = A X A^\\top / a + I` for the state matrix of the centre, None
        if there is none."""
        import scipy.linalg as la

        k = self.n + self.r
        A = self.M[:k, :k] / np.sqrt(self.weights[0])
        if np.max(np.abs(np.linalg.eigvals(A))) >= 1:
            return None
        try:
            X = _sym(la.solve_discrete_lyapunov(A, np.eye(k)))
        except np.linalg.LinAlgError:  # at the edge of stability
            return None
        return X if np.all(np.isfinite(X)) else None

    def bound(self) -> tuple:
        """``(gamma, K)`` checked by eigenvalues."""
        got = self.propose()
        best = (np.inf, None)
        if got is not None:
            K, mult = got
            # enlarging K and the multipliers together gives the state inequality room
            for grow in (0.0, 1e-8, 1e-6, 1e-4, 1e-2):
                g = self.gain((1 + grow) * K, [(1 + grow) * max(t, 1e-300) for t in mult])
                best = min(best, (g, (1 + grow) * K), key=lambda a: a[0])
            if not np.isfinite(best[0]):
                # where the two systems (nearly) agree the best K is singular, and the solver's
                # may have a negative eigenvalue of its rounding size: add a little of a K that
                # decays. Whatever is added, the eigenvalues decide
                extra = self._decaying()
                for part in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4) if extra is not None else ():
                    more = K + part * _top(K) / _top(extra) * extra
                    g = self.gain(more, [(1 + part) * max(t, 1e-300) for t in mult])
                    best = min(best, (g, more), key=lambda a: a[0])
        if not np.isfinite(best[0]):
            raise CertificateError("no storage matrix confirms an error bound")
        return self.units[1] * best[0], self.units[0] * best[1]


# ------------------------------------------------------------------------------- the reduced model


@dataclass(frozen=True, eq=False)
class OutputErrorBound:
    """Bound of the output error :math:`|y_i - \\hat y_i|` at all times
    (:meth:`DataBalancedTruncation.peak_error_bound`).

    - ``epsilon``: one bound per output, the smaller of the next two;
    - ``by_parts``: error of the reduced model against the centre of the set (known matrices), plus
      the distance between the centre and any system of the set;
    - ``by_storage``: one storage matrix for the whole error system (inf when none was found);
    - ``X0``, ``U``: the boxes of initial states and inputs it holds for."""

    epsilon: np.ndarray
    by_parts: np.ndarray
    by_storage: np.ndarray
    X0: Box
    U: Box


@dataclass(frozen=True, eq=False)
class DataBalancedTruncation:
    """A reduced model found from data (:func:`data_balanced_truncation`).

    - ``data``: the :class:`ConsistentLinearSystems` of the full dimension;
    - ``P``, ``Q``: the common Gramians; ``hsv``: the generalised Hankel singular values
      :math:`\\sigma_1 \\ge \\dots \\ge \\sigma_n`, upper bounds of those of the real system;
    - ``W``, ``V``: the projection, :math:`W^\\top V = I`;
    - ``reduced_set``: the reduced models of all systems of the set (Corollary 1);
    - ``reduced``: the member ddma picks, the projection of the centre :math:`\\hat S`
      (:class:`~ddma.core.LinearSystem`)."""

    data: ConsistentLinearSystems
    order: int
    P: np.ndarray
    Q: np.ndarray
    hsv: np.ndarray
    W: np.ndarray
    V: np.ndarray
    reduced_set: ConsistentLinearSystems
    reduced: LinearSystem
    _balanced: ConsistentLinearSystems = field(repr=False, default=None)
    _turn: np.ndarray = field(repr=False, default=None)

    def pair_bound(self) -> float:
        """:math:`2 \\sum_{i > r} \\sigma_i` over the **distinct** neglected values (eq. (17)). It
        bounds the :math:`H_\\infty` distance between a system of the set and *its own* reduced
        model. Which reduced model belongs to the real system is unknown, so this is not a bound for
        ``reduced``."""
        tail = self.hsv[self.order :]
        out, last = 0.0, np.inf
        for s in tail:  # values equal up to rounding count as distinct: larger, still a bound
            if s != last:
                out += 2.0 * float(s)
            last = s
        return out

    def _reduced_matrix(self, model) -> np.ndarray:
        if model is None:
            return self.reduced_set.center
        A, B, C, D = (np.atleast_2d(np.asarray(a, float)) for a in model)
        S = np.block([[A, B], [C, D]])
        r = A.shape[0]
        if S.shape != (r + self.data.p, r + self.data.m):
            raise ValueError("the model needs the inputs and outputs of the data")
        return S

    def error_bound(self, model=None) -> float:
        """:math:`\\gamma_0` with
        :math:`\\|\\hat\\Sigma_0 - \\Sigma\\|_{H_\\infty} \\le \\gamma_0` for every system
        :math:`\\Sigma` that explains the data, so also for the real one (a posteriori bound,
        Proposition 3 and eq. (20) of the source). ``model``: matrices ``(A, B, C, D)``
        of a stable reduced model, default ``reduced``."""
        red = self._reduced_matrix(model)
        return _GainProgram(self._balanced, red, units=self.hsv[[0, 0]]).bound()[0]

    def uniform_error_bound(self) -> float:
        """:math:`\\gamma` with :math:`\\|\\hat\\Sigma - \\Sigma\\|_{H_\\infty} \\le \\gamma` for
        every :math:`\\Sigma` of the set and every :math:`\\hat\\Sigma` of ``reduced_set`` (a priori
        bound, Theorem 3 and eq. (19) of the source)."""
        small = self.reduced_set
        program = _GainProgram(self._balanced, small.center, small, units=self.hsv[[0, 0]])
        return program.bound()[0]

    # -- output errors at single times (R-0170, item 6)

    def _center_pair(self, units=1.0) -> BalancedTruncation:
        """The centre and the reduced model, with the state ``x / units``."""
        A, B, C, D = self.data.split(self.data.center)
        d = units * np.ones(self.data.n)
        A, B, C = A * d / d[:, None], B / d[:, None], C * d
        n, m, p = self.data.n, self.data.m, self.data.p
        full = LinearSystem(
            A=A, B=B, C=C, D=D, state_space=_whole(n), input_space=_whole(m),
            output_space=_whole(p), time=self.reduced.time, name="centre of the consistent systems",
        )  # fmt: skip
        return BalancedTruncation(
            full, self.reduced, self.order, self.hsv, self.W * d[:, None], self.V / d[:, None]
        )

    def _tube(self, run_noise):
        """The shape :math:`\\Pi` and the numbers of the recursion of R-0170, item 6."""
        n = self.data.n
        D = np.zeros((n, n)) if run_noise is None else _psd(run_noise, n)
        key = D.tobytes()
        cache = self.__dict__.setdefault("_tubes", {})
        if key not in cache:
            cache[key] = _tube(self.data, D, self.P)
        return cache[key]

    def output_error_range(self, X0, U, steps: int, run_noise=None) -> tuple:
        """``(lo, hi)``, each (steps + 1, p): :math:`y(k) - \\hat y(k) \\in [lo_k, hi_k]` for every
        system that explains the data, every :math:`x(0)` in the box ``X0`` with
        :math:`\\hat x(0) = W^\\top x(0)`, and every input sequence in the box ``U`` that both
        receive (steps 0 to ``steps``). ``run_noise``: a matrix :math:`D_w` with
        :math:`w w^\\top \\preceq D_w`, or a bound of :math:`|w|`, when the real system is disturbed
        also after the recording. ``y`` is the output without measurement noise."""
        pair = self._center_pair()
        X0, U = _box(X0, self.data.n, "X0"), _box(U, self.data.m, "U")
        lo, hi = error_range(pair, X0, U, steps=int(steps))
        tube = self._tube(run_noise)
        rad = tube.radii(self.data, self._loads(X0, U, int(steps)))
        pad = PAD * (np.maximum(np.abs(lo), np.abs(hi)) + rad)
        return lo - rad - pad, hi + rad + pad

    def _loads(self, X0, U, steps: int) -> np.ndarray:
        """Bounds of :math:`|F^{1/2} (x_k, u_k)|` along the runs of the centre."""
        A, B, _, _ = self.data.split(self.data.center)
        n = self.data.n
        J = self.data.E
        cu, ru = 0.5 * (U.lo + U.hi), 0.5 * (U.hi - U.lo)
        x, Ax = 0.5 * (X0.lo + X0.hi), np.diag(0.5 * (X0.hi - X0.lo))
        spread, out = 0.0, []
        G = B * ru
        now = float(np.sum(np.linalg.norm(J[:, n:] * ru, axis=0)))
        for _ in range(steps + 1):
            start = float(np.sum(np.linalg.norm(J[:, :n] @ Ax, axis=0)))
            out.append(np.linalg.norm(J @ np.concatenate([x, cu])) + start + spread + now)
            spread += float(np.sum(np.linalg.norm(J[:, :n] @ G, axis=0)))
            x, Ax, G = A @ x + B @ cu, A @ Ax, A @ G
        return np.array(out)

    def peak_error_bound(self, X0, U, run_noise=None) -> OutputErrorBound:
        """Bound of :math:`|y_i(k) - \\hat y_i(k)|` for **all** times :math:`k`, otherwise as
        :meth:`output_error_range`."""
        X0, U = _box(X0, self.data.n, "X0"), _box(U, self.data.m, "U")
        d = np.sqrt(np.diag(self.P))
        pair = self._center_pair(d)
        trunc = np.asarray(peak_error_bound(pair, Box(X0.lo / d, X0.hi / d), U).epsilon, float)
        parts = trunc + self._tube(run_noise).level(self.data, X0, U)
        storage = np.full(self.data.p, self._storage_peak(X0, U, run_noise))
        eps = np.minimum(parts, storage) * (1 + PAD)
        return OutputErrorBound(eps, parts, storage, X0, U)

    def _storage_peak(self, X0, U, run_noise) -> float:
        """Bound of :math:`|y - \\hat y|_2` at all times, one storage matrix (R-0170, item 6)."""
        d = np.sqrt(np.diag(self.P))
        T = np.linalg.inv(self._turn / d[:, None]) / d  # balanced states: x = T^-1 (balanced)
        size = np.maximum(np.abs(U.lo), np.abs(U.hi))
        D = None if run_noise is None else _psd(run_noise, self.data.n)
        noisy = D is not None and D.any()
        # |v|^2 <= 1 for the m inputs and the disturbance together
        share = np.sqrt(self.data.m + noisy)
        push = share * T @ _factor(D) if noisy else None
        # starts z0 = M x0, balanced coordinates: z0 z0^T <= count * sum of the squares of its parts
        M = np.vstack([T, self.W.T])
        c, h = 0.5 * (X0.lo + X0.hi), 0.5 * (X0.hi - X0.lo)
        pieces = np.column_stack([M @ c, M * h])
        pieces = pieces[:, np.any(pieces != 0, axis=0)]
        options = [None]
        if pieces.shape[1]:
            options.append(_sym(pieces.shape[1] * pieces @ pieces.T))
        best = np.inf
        decays = (0.8, 0.9, 0.95, 0.975, 0.9875, 0.995)
        slow = _rates(self.data.center[: self.data.n, : self.data.n])[-3:]
        if slow[-1] > 0.995:
            decays += tuple(r**2 for r in slow)
        for decay in decays:
            for starts in options:
                parts = [self.hsv[0] * np.max(share * size) ** 2]
                parts += [
                    _top(a) for a in (starts, push @ push.T if noisy else None) if a is not None
                ]
                k_size = max(parts) or 1.0
                units = k_size, np.sqrt(self.hsv[0] * k_size)
                program = _GainProgram(
                    self._balanced, self.reduced_set.center, weights=(decay, 1 - decay),
                    scale=share * size, push=push, starts=starts, units=units,
                )  # fmt: skip
                try:
                    g, K = program.bound()
                except CertificateError:
                    continue
                w, V = np.linalg.eigh(K)
                if w[0] <= 0:  # singular up to rounding: says nothing about the start
                    continue
                first = float(np.sum(np.linalg.norm((V / np.sqrt(w)).T @ pieces, axis=0)))
                best = min(best, g * max(1.0, first))
        return best

    def as_abstraction(self, X0, U, system=None) -> Abstraction:
        """The :class:`ddma.core.Abstraction` from the real system to the reduced model: an
        approximate bisimulation with the same input on both sides and the precision of
        :meth:`peak_error_bound`, on the pairs reachable from :math:`(x_0, W^\\top x_0)`,
        :math:`x_0 \\in X_0`, under inputs in ``U`` (R-0030). The real system must have no
        disturbance after the recording. ``system``: a record of the real system, if one exists
        (ValueError if it does not explain the data); default an
        :class:`~ddma.core.UnknownSystem`."""
        bound = self.peak_error_bound(X0, U)
        n, p = self.data.n, self.data.p
        if system is None:

            def unknown(x):
                raise ValueError("the output matrix of the real system is unknown")

            system = UnknownSystem(
                _whole(n), bound.U, output_space=_whole(p), initial=bound.X0,
                time=self.reduced.time, output_map=unknown, name="system known from data",
            )  # fmt: skip
        else:
            if not isinstance(system, LinearSystem) or (system.n_x, system.n_u) != (n, self.data.m):
                raise ValueError(f"system must be linear with {n} states and {self.data.m} inputs")
            if system.n_w:
                raise ValueError("the relation is for a system without a disturbance")
            if np.any(system.c):
                raise ValueError(
                    "the relation is for a system without a constant term; record the data with "
                    "one more input that is always 1"
                )
            _check_plain(system)
            allowed = system.input_space
            if not isinstance(allowed, Box):
                raise ValueError("the input space of the system must be a box that contains U")
            if not np.all(allowed.contains([bound.U.lo, bound.U.hi])):
                raise ValueError("U must lie in the input space of the system")
            if np.shape(system.C)[0] != p:
                raise ValueError(f"system must have {p} outputs")
            ss = system.state_space
            if not (isinstance(ss, Box) and np.all(np.isinf(ss.lo)) and np.all(np.isinf(ss.hi))):
                raise ValueError(
                    "the state space of the system must be all of R^n: R-0030 needs every input "
                    "enabled in every state"
                )
            if not isinstance(system.time, DiscreteTime):
                raise ValueError("the system must be in discrete time")
            mine, theirs = self.reduced.time.period, system.time.period
            if None not in (mine, theirs) and not np.isclose(mine, theirs, rtol=1e-12, atol=0):
                raise ValueError(f"system has period {theirs}, the reduced model {mine}")
            D = np.zeros((p, self.data.m)) if system.D is None else system.D
            if not self.data.contains(np.block([[system.A, system.B], [system.C, D]])):
                raise ValueError("the given system does not explain the data with this noise bound")
            if system.output_space is None:
                system = replace(system, output_space=_whole(p))
            system = replace(system, input_space=bound.U, initial=bound.X0)
        reduced = replace(
            self.reduced,
            input_space=bound.U,
            output_space=system.output_space,
            initial=BoxImage(self.W.T.copy(), bound.X0),
        )
        relation = Relation(
            "simulation",
            left="concrete",
            output_match=Distance(),
            precision=Precision(bound.epsilon),
            witness=None,
            interface=SameInput(),
            two_sided=True,
        )
        src = (Citation(SOURCE, "Theorems 1 and 2, Corollary 1"),)
        assumptions = (
            Assumption(
                "data",
                "the real system is linear and time invariant, and the noise of the recording "
                "obeys the given bound",
                certified=False,
            ),
            Assumption(
                "no_disturbance",
                "no noise acts on the real system after the recording",
                certified=False,
            ),
            Assumption(
                "initial_pairing",
                "x(0) in X0 and x_r(0) = W^T x(0)",
                parameters={"X0_lo": bound.X0.lo, "X0_hi": bound.X0.hi},
            ),
            Assumption(
                "shared_inputs",
                "both systems receive the same input, with values in U",
                parameters={"U_lo": bound.U.lo, "U_hi": bound.U.hi},
            ),
            Assumption(
                "rounding", "floating-point rounding is not certified", certified=False
            ),
        )  # fmt: skip
        g_err = Guarantee(
            ErrorBound(metric="|y_i - y_r,i| for all times, per output", value=bound.epsilon),
            assumptions=assumptions,
            sources=src,
            results=("R-0170",),
            note="for every system consistent with the data (R-0170, item 6: elementary)",
        )
        g_rel = Guarantee(
            RelationHolds(relation),
            assumptions=assumptions,
            depends_on=(g_err,),
            sources=src,
            results=("R-0030", "R-0170"),
            note="peak output error bound with shared inputs (R-0030; new, reviewed)",
        )
        method = Method(
            "ddma.data_balanced_truncation", sources=src, parameters={"order": self.order}
        )
        return Abstraction(system, reduced, relation, (g_rel, g_err), method)


def data_balanced_truncation(
    data: ConsistentLinearSystems, order: int, *, gramians=None, period: float | None = None
) -> DataBalancedTruncation:
    """Generalised balanced truncation to ``order`` states, valid for every system that explains the
    data (`burohman2023data`, Section IV-B).

    ``gramians``: ``(P, Q)`` from :func:`common_gramians`, if they are known already (they are
    checked again). ``period``: sampling period of the reduced model's time domain."""
    n = data.n
    r = int(order)
    if not 1 <= r < n:
        raise ValueError(f"order must lie in 1..{n - 1}")
    if gramians is None:
        P, Q = common_gramians(data)
    else:
        P, Q = (_sym(np.asarray(a, float)) for a in gramians)
        S, G, F = data.center, data.G, data.F
        if not (
            _gramian_margin(P, S[:n], G[:n, :n], F, data.m) > 0
            and _gramian_margin(Q, S[:, :n].T, F[:n, :n], G, data.p) > 0
        ):
            raise CertificateError("the given matrices are not Gramians of every consistent system")
    (Lc, _), (Lo, _) = _whiten(P), _whiten(Q)
    U, s, Zt = np.linalg.svd(Lo.T @ Lc)
    if s[r - 1] - s[r] <= 1e-9 * s[0]:
        raise ValueError(f"sigma_{r} = sigma_{r + 1} (numerically): choose another order")
    root = s**-0.5
    W, V = (Lo @ U) * root, (Lc @ Zt.T) * root  # balancing: rows W^T, inverse V
    reduced_set = data.project(W[:, :r], V[:, :r])
    A, B, C, D = reduced_set.split(reduced_set.center)
    clock = DiscreteTime() if period is None else DiscreteTime(period=period)
    reduced = LinearSystem(
        A=A, B=B, C=C, D=D, state_space=_whole(r), input_space=_whole(data.m),
        output_space=_whole(data.p), time=clock,
        name=f"balanced truncation from data ({r} of {n} states)",
    )  # fmt: skip
    return DataBalancedTruncation(
        data, r, P, Q, s, W[:, :r], V[:, :r], reduced_set, reduced, data.project(W, V), V
    )


# ----------------------------------------------------------------- distance of members at each step


def _psd(D, n: int) -> np.ndarray:
    D = np.asarray(D, float)
    D = float(D) ** 2 * np.eye(n) if D.ndim == 0 else D
    if D.shape != (n, n) or not _is_psd(D):
        raise ValueError(f"run_noise must be a bound or a positive semidefinite ({n}, {n}) matrix")
    return _sym(D)


def _box(S, n: int, name: str) -> Box:
    if not isinstance(S, Box):
        lo, hi = S
        S = Box(np.asarray(lo, float), np.asarray(hi, float))
    if S.lo.shape != (n,) or not (np.all(np.isfinite(S.lo)) and np.all(np.isfinite(S.hi))):
        raise ValueError(f"{name} must be a bounded box of dimension {n}")
    return S


@dataclass(frozen=True, eq=False)
class _Tube:
    """:math:`|x_k - \\bar x_k|_{\\Pi^{-1}} \\le \\rho_k` with
    :math:`\\rho_{k+1} = r \\rho_k + a_G \\varphi_k + a_w` for the difference between the runs of a
    member and of the centre (R-0170, item 6)."""

    Pi: np.ndarray
    rate: float
    a_G: float
    a_w: float

    def _output(self, data, load, rho):
        n = data.n
        C, Gy = data.center[n:, :n], np.sqrt(np.maximum(np.diag(data.G)[n:], 0.0))
        R = _factor(self.Pi)
        c = np.linalg.norm(C @ R, axis=1)
        f = np.linalg.norm(data.E[:, :n] @ R, 2)
        load, rho = np.asarray(load)[..., None], np.asarray(rho)[..., None]
        return c * rho + Gy * (load + f * rho)

    def radii(self, data, loads) -> np.ndarray:
        """(steps + 1, p): bound of the output difference at each step."""
        rho = np.zeros(len(loads))
        for k in range(len(loads) - 1):
            rho[k + 1] = self.rate * rho[k] + self.a_G * loads[k] + self.a_w
        return self._output(data, loads, rho)

    def level(self, data, X0, U) -> np.ndarray:
        """(p,): the same at all times (inf when the rate is not below 1)."""
        if not self.rate < 1.0:
            return np.full(data.p, np.inf)
        n = data.n
        L, T = _whiten(self.Pi)
        T, J = T.T, data.E  # |x| in the norm of Pi^-1 is |T x|

        def largest(M, box):  # sup |M b| over the box (triangle inequality)
            c, h = 0.5 * (box.lo + box.hi), 0.5 * (box.hi - box.lo)
            return float(np.linalg.norm(M @ c) + np.sum(np.linalg.norm(M * h, axis=0)))

        B = data.center[:n, n:]
        size = max(largest(T, X0), largest(T @ B, U) / (1.0 - self.rate))
        load = np.linalg.norm(J[:, :n] @ L, 2) * size + largest(J[:, n:], U)
        return self._output(data, load, (self.a_G * load + self.a_w) / (1.0 - self.rate))


def _tube(data: ConsistentLinearSystems, D, gramian) -> _Tube:
    """Shape and rate with the smallest long-run output difference, over a grid of rates and
    for the common Gramian (it shrinks for every member, however slowly); the rate is recomputed by
    eigenvalues for every consistent system."""
    n = data.n
    A, G, F = data.center[:n, :n], data.G[:n, :n], data.F[:n, :n]
    if data.matrices.exact and not D.any():
        # one system, no disturbance: nothing to follow
        d = data.sizes
        P = _stable_shape(A * d / d[:, None]) * np.outer(d, d)
        return _Tube(P, _member_rate(data, P), 0.0, 0.0)
    d = data.sizes
    # a rough size of |F^(1/2) (x, u)|^2: it only guides the choice, the bounds do not use it
    scale = np.concatenate([d, np.ones(data.m)])
    load2 = (data.n + data.m) * _top(data.F * np.outer(scale, scale))
    push = G * load2 + D
    C = data.center[n:, :n]
    best = None
    for rate in (*_rates(A), None):
        Pi = gramian if rate is None else _propose_shape(A, G, F, push, C, rate, d)
        if Pi is None:
            continue
        r = _member_rate(data, Pi)
        if not r < 1.0 and (rate is not None or best is not None):
            continue
        T = _whiten(Pi)[1]
        a_G, a_w = (float(np.sqrt(max(_top(T.T @ X @ T), 0.0))) for X in (G, D))
        cost = (a_G * np.sqrt(load2) + a_w) / max(1.0 - r, 1e-12)
        cost *= float(np.sqrt(_top(C @ Pi @ C.T)))
        if best is None or cost < best[0]:
            best = (cost, _Tube(Pi, r, a_G, a_w))
    return best[1]


def _rates(A) -> tuple:
    """Rates to try: a fixed grid, and for slow systems some between that of ``A`` and 1."""
    grid = (0.5, 0.65, 0.8, 0.88, 0.93, 0.96, 0.98, 0.99, 0.995)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    if not 0.96 < rho < 1:
        return grid
    return tuple(r for r in grid if r > rho) + tuple(1 - c * (1 - rho) for c in (0.85, 0.6, 0.3))


def _stable_shape(A) -> np.ndarray:
    import scipy.linalg as la

    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    if not rho < 1:
        raise CertificateError("the system is not stable")
    q = 0.5 * (1.0 + rho)
    return _sym(la.solve_discrete_lyapunov(A / q, np.eye(A.shape[0])))


def _member_rate(data, Pi) -> float:
    """:func:`~ddma.methods.data_reduced_models.ConsistentSystems.contraction` without feedback:
    an upper bound of :math:`\\|\\Pi^{-1/2} A \\Pi^{1/2}\\|` over the set."""
    n = data.n
    c = data.matrices
    d = np.sqrt(np.maximum(np.diag(Pi), 0.0))
    both = np.outer(d, d)
    if not np.all(d > 0) or _whiten(Pi) is None:
        return np.inf
    A = c.center[:n, :n] * d / d[:, None]
    only_A = ConsistentSystems(A, c.slack[:n, :n] / both, c.gram_factor[:, :n] * d, c.exact)
    return only_A.contraction(np.zeros((0, n)), Pi / both)


def _propose_shape(A, G, F, push, C, rate, sizes):
    """``Pi`` with ``A Pi A^T <= rate^2 Pi`` for every member and ``Pi >= push``, smallest seen
    through ``C``."""
    import cvxpy as cp

    n = A.shape[0]
    both = np.outer(sizes, sizes)
    A, G, F, push = A * sizes / sizes[:, None], G / both, F * both, push / both
    push = push / max(_top(push), 1e-300) + 1e-6 * np.eye(n)
    C = C * sizes
    C = C / max(np.linalg.norm(C, 2), 1e-300)
    Pi, t = cp.Variable((n, n), symmetric=True), cp.Variable(nonneg=True)
    g, f = _top(G), _top(F)
    cons = [Pi >> push]
    if g > 0 and f > 0:
        J, Z = _root(F * np.sqrt(g / f)), np.zeros((n, n))
        G = G * np.sqrt(f / g)
        grid = [
            [rate * Pi - t * G, A @ Pi, Z],
            [Pi @ A.T, rate * Pi, Pi @ J],
            [Z, J @ Pi, t * np.eye(n)],
        ]
        cons.append(cp.bmat(grid) >> 0)
    else:
        cons.append(cp.bmat([[rate * Pi, A @ Pi], [Pi @ A.T, rate * Pi]]) >> 0)
    cost = cp.trace(C @ Pi @ C.T) + 1e-6 * cp.trace(Pi)
    if not _solve(cp.Problem(cp.Minimize(cost), cons)) or Pi.value is None:
        return None
    P = _sym(Pi.value)
    return P * both if np.linalg.eigvalsh(P)[0] > 0 else None


# --------------------------------------------------------------------- inputs planned on the model


@dataclass(eq=False)
class ReducedPlanController:
    """Keep the outputs in the box ``safe`` at the steps ``0..horizon`` with an input sequence
    planned on the reduced model alone.

    For a start :math:`x_0` a linear program looks for inputs in ``U`` that keep the outputs of the
    reduced model inside ``safe`` shrunk by :meth:`DataBalancedTruncation.output_error_range`. The
    real outputs then stay in ``safe``, whichever consistent system is the real one. The plan is
    accepted only if it meets the constraints without a tolerance. Same methods as
    :class:`ddma.core.RefinedController`; the memory is ``(plan, k)`` and the state is measured
    only at the start. ``constant``: the last ``constant`` inputs of the data are fixed numbers
    (their values are those of ``U``, where both ends agree), for example a 1 for a constant term;
    they are left out of the answers."""

    model: DataBalancedTruncation
    safe: Box
    U: Box
    horizon: int
    run_noise: Any = None
    constant: int = 0
    guarantee: Any = None
    measures_plant: bool = field(default=False, init=False)

    def __post_init__(self):
        if not 0 <= self.constant <= self.model.data.m:
            raise ValueError(f"constant must lie in 0..{self.model.data.m}")
        if self.run_noise is not None:
            self.run_noise = np.array(self.run_noise, float)
            self.run_noise.flags.writeable = False
        fixed = self.U.lo[self.model.data.m - self.constant :]
        if np.any(fixed != self.U.hi[self.model.data.m - self.constant :]):
            raise ValueError("the constant inputs need one value in U: equal ends")
        s, N = self.model.reduced, int(self.horizon)
        r, m, p = self.model.order, self.model.data.m, self.model.data.p
        self.CA = np.zeros((N + 1, p, r))
        self.Gu = np.zeros((N + 1, p, N + 1, m))
        M = s.C
        powers = []
        for k in range(N + 1):
            self.CA[k] = M
            powers.append(M @ s.B)
            M = M @ s.A
            self.Gu[k, :, k] = s.D
            for j in range(k):
                self.Gu[k, :, j] = powers[k - 1 - j]
        self.Gu = self.Gu.reshape((N + 1) * p, (N + 1) * m)
        self._plans: dict = {}

    def __setattr__(self, name, value):
        # the plans are kept: they must not outlive the problem that they were checked for
        if name in ("model", "safe", "U", "horizon", "run_noise", "constant") and hasattr(
            self, "_plans"
        ):
            raise AttributeError(f"{name} is fixed: make a new controller")
        super().__setattr__(name, value)

    def plan(self, x0):
        """The input sequence (horizon + 1, m) for ``x0`` (read-only), or None."""
        x0 = np.ravel(np.asarray(x0, float))
        if not np.all(np.isfinite(x0)):
            return None
        key = x0.tobytes()
        if key in self._plans:
            return self._plans[key]
        N = int(self.horizon)
        with np.errstate(over="ignore", invalid="ignore"):
            lo, hi = self.model.output_error_range(Box(x0, x0), self.U, N, self.run_noise)
            base = self.CA @ (self.model.W.T @ x0)
        out = None
        if all(np.all(np.isfinite(a)) for a in (lo, hi, base)):
            out = self._search(lo + base, hi + base)
        self._plans[key] = out
        return out

    def _search(self, lo, hi):
        """Inputs that keep the reduced outputs plus ``[lo, hi]`` in ``safe``, or None. The linear
        program is written in the units of its rows and of ``U``; its answer is then checked in the
        original units, without a tolerance."""
        from scipy.optimize import linprog

        N = int(self.horizon)
        top, low = (self.safe.hi - hi).ravel(), (self.safe.lo - lo).ravel()
        # only a side on which safe is unbounded asks for nothing
        ok_t = np.tile(self.safe.hi < np.inf, N + 1)
        ok_l = np.tile(self.safe.lo > -np.inf, N + 1)
        M = np.vstack([self.Gu[ok_t], -self.Gu[ok_l]])
        b = np.concatenate([top[ok_t], -low[ok_l]])
        if not np.all(np.isfinite(b)):
            return None
        ulo, uhi = np.tile(self.U.lo, N + 1), np.tile(self.U.hi, N + 1)
        mid, half = 0.5 * (ulo + uhi), 0.5 * (uhi - ulo)
        A, c = M * half, b - M @ mid
        size = np.maximum(np.abs(c), np.sum(np.abs(A), axis=1))
        size = np.where(size > 0, size, 1.0)
        for room in (1e-9, 1e-6):
            res = linprog(
                np.zeros(M.shape[1]), A_ub=A / size[:, None], b_ub=c / size - room,
                bounds=(-1, 1), method="highs",
            )  # fmt: skip
            if res.status != 0:
                break
            v = np.clip(mid + half * res.x, ulo, uhi)
            if np.all(M @ v <= b):
                out = v.reshape(N + 1, -1)
                out.flags.writeable = False
                return out
        return None

    def certified(self, x0) -> np.ndarray:
        """One boolean per row of ``x0``: a plan was found and accepted."""
        return np.array([self.plan(x) is not None for x in np.atleast_2d(x0)])

    def controller_object(self) -> ReducedPlanController:
        """The controller itself."""
        return self

    def start(self, x0):
        """First memory, or None when ``x0`` is not certified."""
        plan = self.plan(x0)
        return None if plan is None else (plan, 0)

    def choose(self, x_c=None, memory=None, pick: str = "center", rng=None):
        """``(u, k)``: the planned input; ``(None, None)`` without a memory or after the horizon.
        The input of the last step ``k = horizon`` matters only if it acts on the output directly
        (:math:`D \\ne 0`); then the output of that step is safe only with it."""
        if memory is None or memory[1] > self.horizon:
            return None, None
        plan, k = memory
        return plan[k, : plan.shape[1] - self.constant].copy(), k

    def update(self, memory, u=None, x_c_next=None):
        """Next memory."""
        return memory[0], memory[1] + 1
