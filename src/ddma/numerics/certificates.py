"""Certificate machinery: quadratic certificates from linear matrix inequalities (LMIs).

A *certificate* is a function whose existence proves a property of a system or of a pair of
systems: a Lyapunov function (stability), a simulation or bisimulation function (an
approximate (bi)simulation relation, Girard and Pappas 2007), a barrier function, ... Wave 3
of ddma's plan needs them for simulation functions; this module is the shared part.

What it provides now
--------------------

- :func:`quadratic_decay_certificate`: a symmetric matrix :math:`M` with

  .. math::

     M \\succeq C^\\top C \\quad\\text{and}\\quad
     \\begin{cases}
       A^\\top M + M A + 2 \\lambda M \\preceq 0 & \\text{(continuous time)}\\\\
       A^\\top M A \\preceq \\rho^2 M & \\text{(discrete time)}
     \\end{cases}

  so that :math:`\\|C x\\| \\le \\|x\\|_M := \\sqrt{x^\\top M x}` and :math:`\\|x\\|_M`
  decays at rate :math:`\\lambda` (:math:`\\rho`) along :math:`\\dot x = A x`
  (:math:`x^+ = A x`). These are the LMIs (4.15)-(4.16) of `girard2007constrained`
  (Thm. 4.6, Algorithm 5.4 step 2); the discrete-time form is their analogue [elementary].
  Two backends:

  * ``method="lyapunov"``: one Lyapunov (Stein) equation, as in the proof of
    `girard2007constrained` Prop. 4.3 / 4.8 (the "Lyapunov equations" variant of their
    Sec. 5-6): fast, no optimisation, looser;
  * ``method="sdp"``: semidefinite programming through CVXPY (optional dependency
    ``pip install ddma[sdp]``) with a linear objective (default: the trace of
    :math:`G^\\top M G`, the objective `girard2007constrained` Sec. 5 suggests).

- :func:`check_quadratic_decay`: an independent check of the two inequalities by
  eigenvalues, used on every certificate whatever produced it. A certificate is returned only
  if the check passes within the tolerance; the margins are kept on the record.

Rounding is not certified: the check is in double precision with a relative tolerance
(default :data:`TOL`). Every guarantee built on a certificate lists that as an uncertified
assumption, as the rest of ddma does for floating-point linear algebra.

Room to grow: the record :class:`QuadraticCertificate` is one kind of certificate; polynomial
(sum-of-squares) certificates and certificates of other inequalities can be added next to
it with the same "solve, then check independently" rule.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "TOL",
    "CertificateError",
    "QuadraticCertificate",
    "sdp_available",
    "quadratic_decay_certificate",
    "check_quadratic_decay",
    "positive_part",
]

#: relative tolerance of the eigenvalue checks (scaled by the norms of the matrices)
TOL = 1e-9


class CertificateError(RuntimeError):
    """No certificate was found, or the one found fails the independent check."""


def sdp_available() -> bool:
    """True when CVXPY and an SDP solver (Clarabel or SCS) are installed."""
    try:
        import cvxpy as cp
    except ImportError:
        return False
    return bool({"CLARABEL", "SCS"} & set(cp.installed_solvers()))


def _sym(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    return (X + X.T) / 2


def positive_part(S) -> np.ndarray:
    """The positive semidefinite part :math:`S_+` of a symmetric matrix
    :math:`S = S_+ - S_-` (eigenvalue split), as in the proof of `girard2007constrained`
    Prop. 4.3."""
    w, V = np.linalg.eigh(_sym(S))
    return _sym((V * np.maximum(w, 0.0)) @ V.T)


@dataclass(frozen=True, eq=False)
class QuadraticCertificate:
    """A checked solution :math:`M` of the decay LMIs (:func:`quadratic_decay_certificate`).

    - ``M``: the symmetric matrix;
    - ``rate``: :math:`\\lambda > 0` (continuous time) or :math:`\\rho \\in (0, 1)`
      (discrete time);
    - ``time``: ``"continuous"`` or ``"discrete"``;
    - ``method``: the backend that produced it (``"lyapunov"``, ``"sdp"``, ``"given"``);
    - ``margins``: smallest eigenvalue of :math:`M - C^\\top C` and of the negated decay
      matrix (both :math:`\\ge -` tolerance when the check passed);
    - ``info``: solver details (status, objective, time).
    """

    M: np.ndarray
    rate: float
    time: str
    method: str
    margins: tuple
    info: dict = field(default_factory=dict)

    def norm(self, x) -> np.ndarray:
        """:math:`\\|x\\|_M = \\sqrt{x^\\top M x}` (rows of ``x``; negative rounding clipped)."""
        X = np.atleast_2d(np.asarray(x, dtype=float))
        v = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X, self.M, X), 0.0))
        return v[0] if np.ndim(x) == 1 else v

    def factor(self) -> np.ndarray:
        """A matrix :math:`L` with :math:`L^\\top L = M` (from the eigenvalues; negative
        rounding clipped), so that :math:`\\|x\\|_M = \\|L x\\|_2`."""
        w, V = np.linalg.eigh(self.M)
        return (V * np.sqrt(np.maximum(w, 0.0))).T

    def decrease(self):
        """The decay of :math:`V = \\|x\\|_M` as the record shared by all certificate functions
        (:class:`ddma.core.Decrease`, R-0295)."""
        from ..core.certificate.decrease import Decrease

        return Decrease(self.rate, time="steps" if self.time == "discrete" else "continuous")

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "quadratic_certificate",
            "M": self.M.tolist(),
            "rate": float(self.rate),
            "time": self.time,
            "method": self.method,
            "margins": [float(m) for m in self.margins],
        }


def _sym_norm2(S) -> float:
    """Spectral norm of a symmetric matrix (largest absolute eigenvalue)."""
    w = np.linalg.eigvalsh(_sym(S))
    return float(max(abs(w[0]), abs(w[-1])))


def _decay_matrix(M, A, rate, time) -> np.ndarray:
    if time == "continuous":
        return _sym(A.T @ M + M @ A + 2.0 * rate * M)
    return _sym(A.T @ M @ A - rate**2 * M)


def check_quadratic_decay(M, A, C, rate: float, time: str, tol: float = TOL) -> tuple:
    """Check :math:`M \\succeq C^\\top C` and the decay inequality (see the module) by
    eigenvalues. Returns ``(ok, margins)``: ``margins`` are the smallest eigenvalue of
    :math:`M - C^\\top C` and that of the negated decay matrix; ``ok`` when both are at least
    ``-tol`` times the scale (the largest of :math:`\\|M\\|`, :math:`\\|C^\\top C\\|`, and the
    norms of the terms of the decay matrix)."""
    M, A, C = _sym(M), np.asarray(A, float), np.atleast_2d(np.asarray(C, float))
    if time not in ("continuous", "discrete"):
        raise ValueError("time must be 'continuous' or 'discrete'")
    CtC = C.T @ C
    m1 = float(np.linalg.eigvalsh(M - CtC)[0])
    D = _decay_matrix(M, A, rate, time)
    m2 = float(-np.linalg.eigvalsh(D)[-1])
    # 2-norms of the symmetric terms from their eigenvalues (cheaper than an SVD)
    nM = _sym_norm2(M)
    if time == "continuous":
        scale = max(2 * np.linalg.norm(A.T @ M, 2), 2 * abs(rate) * nM)
    else:
        scale = max(_sym_norm2(A.T @ M @ A), rate**2 * nM)
    scale = max(scale, nM, np.linalg.norm(C, 2) ** 2, 1e-300)
    ok = m1 >= -tol * scale and m2 >= -tol * scale
    return bool(ok), (m1, m2)


# ----------------------------------------------------------------------------- shared work
#
# Choosing a rate (approximate bisimulation tries 12) or certifying one output at a time
# solves many Lyapunov equations with the same matrix A. Its eigenvalues and real Schur form
# are computed once and kept in a small cache keyed by the bytes of A (checked for equality
# on every hit), so the work of one rate is a triangular solve. Results are the same up to
# rounding; every certificate is still checked independently (check_quadratic_decay).

_SPECTRAL_CACHE: OrderedDict = OrderedDict()
_SPECTRAL_LOCK = threading.Lock()
_SPECTRAL_SIZE = 8


def _frozen(X) -> np.ndarray:
    X.setflags(write=False)  # cached arrays are shared: no caller may change them
    return X


def _spectral_entry(A) -> dict:
    """The cache entry of ``A`` (created empty when missing)."""
    A = np.ascontiguousarray(A, dtype=float)
    key = (A.shape, hashlib.blake2b(A.tobytes(), digest_size=16).digest())
    with _SPECTRAL_LOCK:
        entry = _SPECTRAL_CACHE.get(key)
        if entry is not None and np.array_equal(entry["A"], A):
            _SPECTRAL_CACHE.move_to_end(key)
            return entry
        entry = {"A": _frozen(A.copy())}
        _SPECTRAL_CACHE[key] = entry
        while len(_SPECTRAL_CACHE) > _SPECTRAL_SIZE:
            _SPECTRAL_CACHE.popitem(last=False)
        return entry


def _eigvals(A) -> np.ndarray:
    """Eigenvalues of ``A`` (cached)."""
    entry = _spectral_entry(A)
    if "eig" not in entry:
        entry["eig"] = _frozen(np.linalg.eigvals(entry["A"]))
    return entry["eig"]


def _schur(A) -> tuple:
    """Real Schur form ``(T, U)``, :math:`A = U T U^\\top` (cached)."""
    import scipy.linalg as la

    entry = _spectral_entry(A)
    if "schur" not in entry:
        entry["schur"] = tuple(_frozen(X) for X in la.schur(entry["A"], output="real"))
    return entry["schur"]


def _stability_margin(A, time, cache: bool = False) -> float:
    """Stability margin (continuous: -max Re eig; discrete: spectral radius); ``cache=True``
    for a matrix that will be used again (eigenvalues kept in the shared cache)."""
    ev = _eigvals(A) if cache else np.linalg.eigvals(A)
    if time == "continuous":
        return float(-np.max(ev.real))  # > 0 iff Hurwitz
    return float(np.max(np.abs(ev)))  # < 1 iff Schur


def _positive_part_lowrank(G, S) -> np.ndarray:
    """:math:`(G S G^\\top)_+` for a tall ``G`` (n x q, q < n) and a symmetric ``S``
    (q x q): with :math:`G = Q R` (thin QR) and :math:`R S R^\\top = Z \\Lambda Z^\\top`,
    it is :math:`Q Z \\Lambda_+ Z^\\top Q^\\top` (same as :func:`positive_part` up to
    rounding, without an n x n eigendecomposition)."""
    Q, R = np.linalg.qr(G)
    w, Z = np.linalg.eigh(_sym(R @ S @ R.T))
    QZ = Q @ Z
    return _sym((QZ * np.maximum(w, 0.0)) @ QZ.T)


def _lyapunov_rhs(A, C, rate, time) -> np.ndarray:
    """:math:`Q_+` of :func:`_lyapunov` (positive part of the decay matrix of :math:`C^\\top C`)."""
    n, p = A.shape[0], C.shape[0]
    if time == "continuous":
        As = A + rate * np.eye(n)
        if 2 * p < n:
            Ip, Z = np.eye(p), np.zeros((p, p))
            return _positive_part_lowrank(
                np.hstack([As.T @ C.T, C.T]), np.block([[Z, Ip], [Ip, Z]])
            )
        CtC = C.T @ C
        return positive_part(As.T @ CtC + CtC @ As)
    if 2 * p < n:
        S = np.diag(np.r_[np.ones(p), np.full(p, -(rate**2))])
        return _positive_part_lowrank(np.hstack([A.T @ C.T, C.T]), S)
    CtC = C.T @ C
    return positive_part(A.T @ CtC @ A - rate**2 * CtC)


def _quasi_upper_mask(T) -> np.ndarray:
    """Entries that are structurally zero in the quasi-upper-triangular ``T``."""
    n = T.shape[0]
    mask = np.tril(np.ones((n, n), dtype=bool), -1)
    sub = np.flatnonzero(np.diag(T, -1) != 0)
    mask[sub + 1, sub] = False
    return mask


def _lyapunov(A, C, rate, time) -> np.ndarray:
    import scipy.linalg as la

    CtC = C.T @ C
    # continuous: M = C^T C + N, (A + rate I)^T N + N (A + rate I) = -Q_+,
    #   Q_+ the positive part of (A + rate I)^T C^T C + C^T C (A + rate I);
    # discrete: M = C^T C + N, A^T N A - rate^2 N <= -(A^T C^T C A - rate^2 C^T C);
    #   divided by rate^2: Ar^T N Ar - N = -Q_+ / rate^2, Ar = A / rate, Q_+ the positive part.
    # Both are solved in the shared real Schur basis of A (A = U T U^T, N = U Y U^T); the
    # discrete one through the bilinear map G = (T/rate - I)(T/rate + I)^{-1}, as SciPy does:
    # G^T Y + Y G = -2 (T/rate + I)^{-T} U^T (Q_+ / rate^2) U (T/rate + I)^{-1}.
    Qp = _lyapunov_rhs(A, C, rate, time)
    T, U = _schur(A)
    n = A.shape[0]
    F = U.T @ Qp @ U
    Y, scale, info = None, 1.0, 1
    if time == "continuous":
        G, H = T + rate * np.eye(n), F
    elif n >= 10:  # below 10 states SciPy solves directly (Kronecker form): kept
        Tr = T / rate
        Tp = Tr + np.eye(n)
        try:
            D = np.linalg.inv(Tp)
        except np.linalg.LinAlgError:
            D = None
        # an eigenvalue of A near -rate makes the bilinear map ill-conditioned: SciPy instead
        if D is not None and np.linalg.norm(D, 1) * np.linalg.norm(Tp, 1) < 1e8:
            G = (Tr - np.eye(n)) @ D
            G[_quasi_upper_mask(T)] = 0.0
            H = 2.0 * D.T @ (F / rate**2) @ D
        else:
            G = None
    else:
        G = None
    if G is not None:
        Y, scale, info = la.lapack.dtrsyl(G, G, -H, trana="T", tranb="N")
    if info != 0 or not np.all(np.isfinite(Y)):  # ill-conditioned or small: SciPy's solvers
        if time == "continuous":
            As = A + rate * np.eye(n)
            N = la.solve_continuous_lyapunov(As.T, -Qp)
        else:
            N = la.solve_discrete_lyapunov((A / rate).T, Qp / rate**2)
    else:
        N = U @ (Y / scale) @ U.T
    N = _sym(N)
    return _sym(CtC + N)


def _sdp(A, C, rate, time, objective, solver, margin):
    import cvxpy as cp

    n = A.shape[0]
    CtC = _sym(C.T @ C)
    M = cp.Variable((n, n), symmetric=True)
    scale = max(np.linalg.norm(A, 2), 1.0)
    eps = margin * max(np.linalg.norm(CtC, 2), 1.0)
    cons = [M - CtC >> eps * np.eye(n)]
    if time == "continuous":
        cons.append(A.T @ M + M @ A + 2 * rate * M << -eps * scale * np.eye(n))
    else:
        cons.append(A.T @ M @ A - rate**2 * M << -eps * scale**2 * np.eye(n))
    obj, more = objective(M, cp) if callable(objective) else (None, [])
    if obj is None:
        G = np.eye(n) if objective is None else np.asarray(objective, float)
        obj = cp.trace(G.T @ M @ G)
    cons.extend(more)
    prob = cp.Problem(cp.Minimize(obj), cons)
    solvers = (
        [solver] if solver else [s for s in ("CLARABEL", "SCS") if s in cp.installed_solvers()]
    )
    last = None
    for s in solvers:
        try:
            prob.solve(solver=s)
        except Exception as e:  # solver failure: try the next one
            last = e
            continue
        if prob.status in ("optimal", "optimal_inaccurate") and M.value is not None:
            return _sym(M.value), {"status": prob.status, "solver": s, "objective": prob.value}
        last = prob.status
    raise CertificateError(f"the SDP found no certificate (last status: {last})")


def quadratic_decay_certificate(
    A,
    C,
    rate: float,
    time: str = "continuous",
    method: str = "lyapunov",
    objective: Any = None,
    solver: str | None = None,
    margin: float = 1e-7,
    tol: float = TOL,
) -> QuadraticCertificate:
    """Find and check a matrix :math:`M` with :math:`M \\succeq C^\\top C` and the decay
    inequality at ``rate`` (see the module).

    - ``time="continuous"``: needs :math:`A + \\lambda I` Hurwitz (``rate`` = :math:`\\lambda`
      below the stability margin :math:`-\\max \\operatorname{Re} \\operatorname{eig} A`);
      ``time="discrete"``: needs :math:`\\rho` (``rate``) above the spectral radius and below 1.
    - ``method="lyapunov"``: :math:`M = C^\\top C + N` with :math:`N` the solution of one
      Lyapunov equation with the positive part of the right-hand side
      (`girard2007constrained`, proof of Prop. 4.3 and 4.8).
    - ``method="sdp"``: minimise ``objective`` over the LMIs with a small strict ``margin``;
      ``objective`` is a matrix :math:`G` (minimise :math:`\\operatorname{tr} G^\\top M G`,
      default :math:`G = I`) or a callable ``(M, cvxpy) -> (expression, constraints)``.

    The result is checked by :func:`check_quadratic_decay` with tolerance ``tol``;
    :class:`CertificateError` if it fails or if no solution exists.
    """
    A = np.asarray(A, dtype=float)
    C = np.atleast_2d(np.asarray(C, dtype=float))
    if A.ndim != 2 or A.shape[0] != A.shape[1] or C.shape[1] != A.shape[0]:
        raise ValueError("A must be square and C must have as many columns as A")
    rate = float(rate)
    margin_ = _stability_margin(A, time, cache=method == "lyapunov")
    if time == "continuous":
        if not 0 < rate < margin_:
            raise CertificateError(
                f"rate must lie in (0, {margin_:.4g}): A + rate I must be Hurwitz "
                "(girard2007constrained, Algorithm 5.4 step 2)"
            )
    elif time == "discrete":
        if not margin_ < rate < 1:
            raise CertificateError(
                f"rate must lie in ({margin_:.4g}, 1): above the spectral radius of A"
            )
    else:
        raise ValueError("time must be 'continuous' or 'discrete'")
    if method == "lyapunov":
        M, info = _lyapunov(A, C, rate, time), {}
    elif method == "sdp":
        if solver is not None:
            try:
                import cvxpy as cp
            except ImportError as exc:
                raise ImportError("method='sdp' needs CVXPY: pip install ddma[sdp]") from exc
            if solver.upper() not in cp.installed_solvers():
                raise ImportError(f"SDP solver {solver!r} is not installed for CVXPY")
        elif not sdp_available():
            raise ImportError(
                "method='sdp' needs CVXPY with Clarabel or SCS: pip install ddma[sdp]"
            )
        M, info = _sdp(A, C, rate, time, objective, solver, margin)
    else:
        raise ValueError("method must be 'lyapunov' or 'sdp'")
    ok, margins = check_quadratic_decay(M, A, C, rate, time, tol)
    if not ok:
        raise CertificateError(
            f"the {method} solution fails the independent check (margins {margins[0]:.3g}, "
            f"{margins[1]:.3g})"
        )
    return QuadraticCertificate(M, rate, time, method, margins, info)
