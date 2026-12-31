"""Hierarchical control through approximate simulation (Girard and Pappas 2009).

A concrete linear system and a simpler abstract one (continuous time, as in the source),

.. math::

   \\Sigma:\\ \\dot x = A x + B u,\\ y = C x, \\qquad
   \\hat\\Sigma:\\ \\dot{\\hat x} = F \\hat x + G \\hat u,\\ \\hat y = H \\hat x,

(source notation: :math:`z, v, w` for :math:`\\hat x, \\hat u, \\hat y`). A controller designed
for :math:`\\hat\\Sigma` is run on :math:`\\Sigma` through the **interface**

.. math::

   u = R \\hat u + Q \\hat x + K (x - P \\hat x),

and the **simulation function**
:math:`V(\\hat x, x) = \\sqrt{(x - P\\hat x)^\\top M (x - P\\hat x)}`
bounds the output distance along the joint runs (theory register R-0041, published):

- `girard2009hierarchical` **Thm. 2**: if :math:`P F = A P + B Q` (8), :math:`H = C P` (9),
  :math:`M \\succeq C^\\top C` (4) and :math:`(A + BK)^\\top M + M (A + BK) \\preceq -2\\lambda M`
  (5) with :math:`\\lambda > 0`, then :math:`V` is a simulation function of :math:`\\hat\\Sigma`
  by :math:`\\Sigma` with the interface above, for any :math:`R`, and
  :math:`\\gamma(\\nu) = \\|\\sqrt M (BR - PG)\\| \\nu / \\lambda` (10);
- **Thm. 1**: along the joint runs,
  :math:`\\|\\hat y(t) - y(t)\\| \\le \\max(V(\\hat x(0), x(0)), \\gamma(\\|\\hat u\\|_\\infty))`;
- **Prop. 1**: :math:`R = (B^\\top M B)^{-1} B^\\top M P G` minimises :math:`\\gamma`;
- **Prop. 2** (:math:`Q = 0`): :math:`\\|u\\|_\\infty \\le \\|R\\|\\nu + \\|K \\sqrt{M^{-1}}\\|
  \\max(V(\\hat x(0), x(0)), \\gamma(\\nu))` for :math:`\\|\\hat u\\|_\\infty \\le \\nu`;
- **Lemmas 2-3, Thm. 4** (Sec. 4): an injective :math:`P` with :math:`\\operatorname{im}(AP)
  \\subseteq \\operatorname{im} P + \\operatorname{im} B` and
  :math:`\\operatorname{im} P + \\ker C = \\mathbb R^n` gives an abstract system
  (:func:`abstract_system`): :math:`AP = PF - BQ`, :math:`H = CP`, :math:`G = [\\Pi B,\\ \\Pi A D]`
  with :math:`I_n = P\\Pi + DE`, :math:`\\operatorname{im} D \\subseteq \\ker C`; then (8)-(9)
  hold and :math:`\\hat\\Sigma` is :math:`\\Pi`-related to :math:`\\Sigma` (every concrete
  output trajectory is an abstract one, Thm. 3). With :math:`\\operatorname{im} P`
  :math:`A`-invariant, :math:`Q = 0` (:func:`invariant_abstraction_map`, end of Sec. 4.3).

Design of :math:`K, M, \\lambda` (the source's Lemma 1 and LMIs (6)-(7); "the minimization of
:math:`\\gamma` over all design variables ... is out of the scope", Remark 1): ``method=
"lyapunov"`` takes an LQR gain (or the given ``K``) and one Lyapunov equation
(:func:`ddma.numerics.certificates.quadratic_decay_certificate`) at several rates and keeps the
smallest :math:`\\gamma`; ``method="sdp"`` solves (6)-(7) in :math:`\\bar M = M^{-1}`, :math:`\\bar
K = K \\bar M` together with :math:`R` (fixed when given) and the Schur form of
:math:`\\|\\sqrt M (BR - PG)\\|^2 \\le t` (``[[t I, (BR - PG)^T], [BR - PG, \\bar M]] >= 0``),
minimising :math:`t` at each rate (with ``K`` given, :math:`\\bar K = K \\bar M` is linear in
:math:`\\bar M`); optionally :math:`\\|K\\sqrt{M^{-1}}\\| \\le` ``input_gain`` (Prop. 2's factor;
``[[g^2 I, \\bar K], [\\bar K^T, \\bar M]] >= 0``). These are ddma's design steps (Schur
complements, [elementary]); they do not enter the guarantee: whatever produced
:math:`(K, M, \\lambda)`, :math:`R` is then set by Prop. 1 and (4)-(5) are re-checked by
eigenvalues (:func:`ddma.numerics.certificates.check_quadratic_decay`) before a result is returned.

Discrete time is not in the source and is not offered here; the discrete-time measuring
interface with disturbances and exact ranges is :mod:`ddma.methods.reduced_control` (R-0038), which
can use :func:`invariant_reduction` (the abstraction map of Sec. 4.3) as its reduced model.

Rounding is not certified: the checks are in double precision with relative tolerances
(listed as an uncertified assumption on every guarantee).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.certificate.decrease import Decrease
from ..core.geometry.sets import Box
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, ErrorBound, Guarantee, RelationHolds
from ..core.relation.relations import Distance, Precision, Relation
from ..core.system.statespace import LinearSystem
from ..core.system.timedomain import is_continuous_time
from ..numerics.certificates import (
    TOL,
    CertificateError,
    QuadraticCertificate,
    _stability_margin,
    check_quadratic_decay,
    quadratic_decay_certificate,
    sdp_available,
)
from .approximate_bisimulation import LevelSetWitness, _common_output_space

__all__ = [
    "GP09",
    "LinearInterface",
    "AbstractionMap",
    "SimulationFunction",
    "HierarchicalDesign",
    "matching_residuals",
    "abstraction_map_conditions",
    "abstract_system",
    "invariant_abstraction_map",
    "simulation_function",
    "simulate",
    "invariant_reduction",
]

GP09 = "girard2009hierarchical"
#: relative tolerance of the linear matrix equations (8)-(9) and of Lemmas 2-3
EQ_TOL = 1e-9

# ----------------------------------------------------------------------------- records


@dataclass(frozen=True, eq=False)
class LinearInterface:
    """The interface :math:`u = R \\hat u + Q \\hat x + K (x - P \\hat x)`
    (`girard2009hierarchical` Thm. 2); ``R`` (m, q), ``Q`` (m, r), ``K`` (m, n), ``P`` (n, r).
    Implements the :class:`ddma.core.Interface` protocol (abstract to concrete input)."""

    R: np.ndarray
    Q: np.ndarray
    K: np.ndarray
    P: np.ndarray
    name: str = field(default="linear_interface", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The concrete input answering ``u_a`` at the pair ``(x_c, x_a)``."""
        x_c, x_a = np.asarray(x_c, float), np.asarray(x_a, float)
        return (
            self.R @ np.atleast_1d(np.asarray(u_a, float))
            + self.Q @ x_a
            + self.K @ (x_c - self.P @ x_a)
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "interface",
            "name": self.name,
            "R": self.R.tolist(),
            "Q": self.Q.tolist(),
            "K": self.K.tolist(),
            "P": self.P.tolist(),
        }


@dataclass(frozen=True, eq=False)
class AbstractionMap:
    """The abstract system of `girard2009hierarchical` Thm. 4 for an abstraction map ``P``.

    - ``P`` (n, r) injective, ``Pi`` (r, n), ``D`` (n, n - r), ``E`` (n - r, n) with
      :math:`I_n = P\\Pi + DE`, :math:`\\Pi P = I_r`, :math:`CD = 0` (Lemma 3, (15)-(16));
    - ``F`` (r, r), ``Q`` (m, r) with :math:`AP = PF - BQ` (Lemma 2), ``H`` = :math:`CP`;
    - ``G_full`` = :math:`[\\Pi B,\\ \\Pi A D]` (Thm. 4) and ``G`` = ``G_full @ T_pinv``, a
      basis of its image (the abstract input :math:`\\hat u = T v` of the source's
      :math:`v`; Sec. 5 makes the same change, :math:`G' = I_k`), ``T`` (q, q_full);
    - ``system``: the abstract :class:`~ddma.core.LinearSystem` :math:`(F, G, H)`, inputs
      unconstrained;
    - ``residuals``: relative residuals of (8), (9) and of :math:`C = H\\Pi` (12).
    """

    P: np.ndarray
    Pi: np.ndarray
    D: np.ndarray
    E: np.ndarray
    F: np.ndarray
    Q: np.ndarray
    H: np.ndarray
    G_full: np.ndarray
    G: np.ndarray
    T: np.ndarray
    system: Any
    residuals: dict

    @property
    def invariant(self) -> bool:
        """True when :math:`Q = 0` (:math:`\\operatorname{im} P` is :math:`A`-invariant)."""
        return not np.any(self.Q)

    def relate(self, x) -> np.ndarray:
        """:math:`\\Pi x`, the abstract state that a concrete state maps to (Thm. 3)."""
        return np.asarray(x, float) @ self.Pi.T

    def abstract_input(self, x, u) -> np.ndarray:
        """The abstract input that reproduces :math:`\\Pi(Ax + Bu)` (proof of Thm. 4):
        :math:`T (u - Q\\Pi x,\\ E x)`."""
        x, u = np.asarray(x, float), np.atleast_1d(np.asarray(u, float))
        v = np.concatenate([u - self.Q @ (self.Pi @ x), self.E @ x])
        return self.T @ v


def _rel(res, *scale) -> float:
    s = max([np.linalg.norm(a) for a in scale] + [1e-300])
    return float(np.linalg.norm(res) / s)


def matching_residuals(A, B, C, F, G, H, P, Q) -> dict:
    """Relative residuals of the linear matrix equations (8) :math:`PF = AP + BQ` and (9)
    :math:`H = CP` of `girard2009hierarchical` Thm. 2 (``G`` is not part of them; kept in the
    signature so that the six matrices of the pair are passed together)."""
    A, B, C, F, H, P, Q = (np.atleast_2d(np.asarray(a, float)) for a in (A, B, C, F, H, P, Q))
    return {
        "(8)": _rel(P @ F - A @ P - B @ Q, P @ F, A @ P, B @ Q),
        "(9)": _rel(H - C @ P, H, C @ P),
    }


def _rank(X, tol=EQ_TOL) -> int:
    if X.size == 0:
        return 0
    s = np.linalg.svd(X, compute_uv=False)
    return int(np.sum(s > tol * max(s[0], 1e-300)))


def abstraction_map_conditions(A, B, C, P) -> dict:
    """The conditions of `girard2009hierarchical` Lemmas 2-3 on an abstraction map ``P``:
    ``"injective"``, ``"(13)"`` :math:`\\operatorname{im}(AP) \\subseteq \\operatorname{im} P +
    \\operatorname{im} B`, ``"(14)"`` :math:`\\operatorname{im} P + \\ker C = \\mathbb R^n`
    (equivalently :math:`\\operatorname{rank}(CP) = \\operatorname{rank} C`), ``"invariant"``
    :math:`\\operatorname{im}(AP) \\subseteq \\operatorname{im} P` (Sec. 4.3; then
    :math:`Q = 0`). Ranks by singular values with relative tolerance :data:`EQ_TOL`."""
    A, B, C, P = (np.atleast_2d(np.asarray(a, float)) for a in (A, B, C, P))
    r = P.shape[1]
    PB = np.hstack([P, B])
    rk_PB = _rank(PB)
    return {
        "injective": _rank(P) == r,
        "(13)": _rank(np.hstack([PB, A @ P])) == rk_PB,
        "(14)": _rank(C @ P) == _rank(C),
        "invariant": _rank(np.hstack([P, A @ P])) == _rank(P),
    }


def _null(X, tol=EQ_TOL) -> np.ndarray:
    """Orthonormal basis of the kernel of ``X`` (columns)."""
    n = X.shape[1]
    if X.size == 0:
        return np.eye(n)
    _, s, Vt = np.linalg.svd(X)
    rk = int(np.sum(s > tol * max(s[0] if s.size else 0.0, 1e-300)))
    return Vt[rk:].T


def abstract_system(system, P, *, compress: bool = True) -> AbstractionMap:
    """The abstract system of `girard2009hierarchical` Thm. 4 for the abstraction map ``P``.

    Checks Lemmas 2-3 (:func:`abstraction_map_conditions`), takes :math:`D` = a basis of a
    complement of :math:`\\ker C \\cap \\operatorname{im} P` inside :math:`\\ker C` (so that
    :math:`\\operatorname{im} D \\subseteq \\ker C`, :math:`\\operatorname{im} P \\oplus
    \\operatorname{im} D = \\mathbb R^n`, (15)), :math:`[\\Pi; E] = [P\\ D]^{-1}` (16), and
    :math:`F, Q` from :math:`AP = PF - BQ`: :math:`F = \\Pi A P`, :math:`Q = 0` when
    :math:`\\operatorname{im} P` is :math:`A`-invariant, else the least-squares solution of
    :math:`[P\\ {-B}][F; Q] = AP` (exact by Lemma 2). ``compress`` replaces :math:`G` by a
    basis of its image (see :class:`AbstractionMap`). The algebra is the same in discrete time;
    the abstract system gets the concrete system's time domain."""
    if not isinstance(system, LinearSystem):
        raise TypeError("system must be a ddma.core.LinearSystem")
    A, B, C = system.A, system.B, system.C
    n = A.shape[0]
    P = np.atleast_2d(np.asarray(P, float))
    if P.shape[0] != n:
        raise ValueError(f"P must have {n} rows")
    r = P.shape[1]
    cond = abstraction_map_conditions(A, B, C, P)
    for key, what in (
        ("injective", "P must be injective"),
        ("(13)", "im(AP) must lie in im(P) + im(B) (Lemma 2, (13))"),
        ("(14)", "im(P) + ker(C) must be R^n (Lemma 3, (14))"),
    ):
        if not cond[key]:
            raise ValueError(what)
    N = _null(C)  # ker C
    # complement of ker C ∩ im P inside ker C: columns of the kernel basis taken greedily
    # while [P, D] keeps full column rank
    cols = []
    cur = P.copy()
    for j in range(N.shape[1]):
        cand = np.hstack([cur, N[:, [j]]])
        if _rank(cand) == cand.shape[1]:
            cols.append(j)
            cur = cand
    D = N[:, cols]
    if P.shape[1] + D.shape[1] != n:  # cannot happen when (14) holds
        raise ValueError("no complement D of im(P) inside ker(C)")
    T_inv = np.linalg.inv(np.hstack([P, D]))
    Pi, E = T_inv[:r], T_inv[r:]
    if cond["invariant"]:
        F = Pi @ A @ P
        Q = np.zeros((B.shape[1], r))
    else:
        sol, *_ = np.linalg.lstsq(np.hstack([P, -B]), A @ P, rcond=None)
        F, Q = sol[:r], sol[r:]
    H = C @ P
    G_full = np.hstack([Pi @ B, Pi @ A @ D])
    if compress and G_full.size:
        U_, s, Vt = np.linalg.svd(G_full, full_matrices=False)
        k = int(np.sum(s > EQ_TOL * max(s[0] if s.size else 0.0, 1e-300)))
        G = U_[:, :k]
        T = s[:k, None] * Vt[:k]  # G_full v = G (T v)
    else:
        G, T = G_full, np.eye(G_full.shape[1])
    q = G.shape[1]
    res = matching_residuals(A, B, C, F, G, H, P, Q)
    res["(12)"] = _rel(C - H @ Pi, C)
    if max(res.values()) > 1e-7:
        raise ValueError(f"the matching equations fail numerically: {res}")
    abstract = LinearSystem(
        A=F,
        B=G,
        C=H,
        state_space=Box(np.full(r, -np.inf), np.full(r, np.inf)),
        input_space=Box(np.full(q, -np.inf), np.full(q, np.inf)),
        time=system.time,
        name=(system.name + " " if system.name else "") + f"(GP09 abstraction, r={r})",
    )
    return AbstractionMap(P, Pi, D, E, F, Q, H, G_full, G, T, abstract, res)


def invariant_abstraction_map(A, C, order: int, B=None, select: str | None = None, time=None):
    """A real basis ``P`` (n, ``order``) of an :math:`A`-invariant subspace with
    :math:`\\operatorname{im} P + \\ker C = \\mathbb R^n` (end of `girard2009hierarchical`
    Sec. 4.3: "it is sufficient to choose P as a matrix spanning an arbitrary A-invariant
    subspace of dimension greater than or equal to k"; then :math:`Q = 0`).

    Modes (eigenvalues; a complex pair counts twice and is kept or dropped together) are
    ranked by ``select`` (default ``"dominant"`` when ``B`` is given, else ``"slowest"``):
    ``"slowest"`` (largest real part in continuous time, largest modulus
    in discrete time) or ``"dominant"`` (largest :math:`\\|C v_i\\| \\|w_i^\\top B\\|` divided by
    the distance to the stability boundary, :math:`v_i, w_i` right and left eigenvectors; needs
    ``B``), and taken in that order; a mode is skipped if it would overshoot ``order`` (a
    pair at the last slot) or leave a gap that the later modes cannot fill. Raises if the
    chosen span misses (14). Needs a diagonalisable :math:`A` (distinct eigenvalues
    suffice). ``time``: ``"continuous"`` (default) or ``"discrete"``, for the ranking only."""
    import scipy.linalg as la

    A = np.atleast_2d(np.asarray(A, float))
    C = np.atleast_2d(np.asarray(C, float))
    n = A.shape[0]
    order = int(order)
    if not 1 <= order <= n:
        raise ValueError("order must be between 1 and n")
    lam, W, V = la.eig(A, left=True, right=True)
    if np.linalg.cond(V) > 1e10:
        raise ValueError("A is not (numerically) diagonalisable: give P directly")
    disc = time == "discrete"
    if select is None:
        select = "slowest" if B is None else "dominant"
    if select == "slowest":
        score = np.abs(lam) if disc else lam.real
    elif select == "dominant":
        if B is None:
            raise ValueError("select='dominant' needs B")
        B = np.atleast_2d(np.asarray(B, float))
        # w_i^H v_i normalisation
        nrm = np.abs(np.sum(W.conj() * V, axis=0))
        gain = np.linalg.norm(C @ V, axis=0) * np.linalg.norm(W.conj().T @ B, axis=1) / nrm
        dist = (1 - np.abs(lam)) if disc else -lam.real
        score = gain / np.maximum(np.abs(dist), 1e-12)
    else:
        raise ValueError("select must be 'slowest' or 'dominant'")
    order_idx = np.argsort(-score, kind="stable")
    used = np.zeros(n, bool)
    blocks = []  # (columns, size) in ranking order; a complex pair is one block of size 2
    for i in order_idx:
        if used[i]:
            continue
        if abs(lam[i].imag) > 1e-12 * max(1.0, abs(lam[i])):
            dist_c = np.abs(lam - lam[i].conj())
            dist_c[used | (np.arange(n) == i)] = np.inf
            j = int(np.argmin(dist_c))
            used[i] = used[j] = True
            blocks.append(([V[:, i].real, V[:, i].imag], 2))
        else:
            used[i] = True
            blocks.append(([V[:, i].real], 1))

    def fillable(rem, rest):
        ones = sum(1 for _, sz in rest if sz == 1)
        twos = sum(1 for _, sz in rest if sz == 2)
        return any(rem - 2 * b <= ones for b in range(min(twos, rem // 2) + 1))

    cols, dim = [], 0
    for b, (c, sz) in enumerate(blocks):
        if dim + sz <= order and fillable(order - dim - sz, blocks[b + 1 :]):
            cols += c
            dim += sz
        if dim == order:
            break
    if dim != order:
        raise ValueError(f"no A-invariant subspace of dimension {order} from whole modes")
    P, _ = np.linalg.qr(np.column_stack(cols))
    if _rank(C @ P) != _rank(C):
        raise ValueError(
            "the chosen invariant subspace misses (14): im(P) + ker(C) != R^n "
            "(take a larger order or another selection)"
        )
    return P


# ----------------------------------------------------------------------------- simulation function


@dataclass(frozen=True, eq=False)
class SimulationFunction:
    """:math:`V(\\hat x, x) = \\|x - P\\hat x\\|_M` with interface (`girard2009hierarchical`
    Thm. 2).

    - ``certificate``: the checked :math:`M` and rate :math:`\\lambda` for :math:`A + BK`
      (:class:`ddma.numerics.certificates.QuadraticCertificate`);
    - ``interface``: :class:`LinearInterface`;
    - ``gain``: :math:`\\|\\sqrt M (BR - PG)\\| / \\lambda`, so :math:`\\gamma(\\nu)` =
      ``gain * nu`` (10);
    - ``input_factor``: :math:`\\|K\\sqrt{M^{-1}}\\|` (Prop. 2).
    """

    certificate: QuadraticCertificate
    interface: LinearInterface
    gain: float
    input_factor: float

    @property
    def M(self) -> np.ndarray:
        """The matrix :math:`M`."""
        return self.certificate.M

    @property
    def rate(self) -> float:
        """:math:`\\lambda`."""
        return float(self.certificate.rate)

    def value(self, x_c, x_a) -> float:
        """:math:`V(\\hat x, x)` with ``x_c`` = :math:`x`, ``x_a`` = :math:`\\hat x` (the order of
        :class:`ddma.methods.approximate_bisimulation.LevelSetWitness`)."""
        e = np.ravel(x_c) - self.interface.P @ np.ravel(x_a)
        return float(self.certificate.norm(e))

    def decrease(self) -> Decrease:
        """The inequality :math:`\\dot V \\le -\\lambda V + \\lambda\\gamma(\\nu)` as the record
        shared by all certificate functions (:class:`ddma.core.Decrease`, R-0295); its largest
        value is :meth:`output_bound`."""
        return Decrease(self.rate, gain=self.rate * self.gain, time="continuous")

    def gamma(self, nu: float) -> float:
        """:math:`\\gamma(\\nu)` (10)."""
        return float(self.gain * nu)

    def output_bound(self, nu: float, v0: float = 0.0) -> float:
        """Thm. 1: :math:`\\max(V_0, \\gamma(\\nu))` bounds :math:`\\|\\hat y(t) - y(t)\\|` for
        all :math:`t` when :math:`\\|\\hat u\\|_\\infty \\le \\nu` and :math:`V(\\hat x(0), x(0))
        \\le V_0`."""
        return float(max(v0, self.gamma(nu)))

    def input_bound(self, nu: float, v0: float = 0.0) -> float:
        """Prop. 2 (needs :math:`Q = 0`): :math:`\\|u\\|_\\infty \\le \\|R\\|\\nu + \\|K
        \\sqrt{M^{-1}}\\| \\max(V_0, \\gamma(\\nu))`."""
        if np.any(self.interface.Q):
            raise ValueError("Prop. 2 needs Q = 0")
        return float(
            np.linalg.norm(self.interface.R, 2) * nu + self.input_factor * self.output_bound(nu, v0)
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "simulation_function",
            "form": "quadratic",
            "certificate": self.certificate.to_dict(),
            "interface": self.interface.to_dict(),
            "gain": float(self.gain),
            "input_factor": float(self.input_factor),
        }


def _sqrtm_psd(M):
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    return (V * np.sqrt(np.maximum(w, 0.0))) @ V.T


def _gain_and_R(M, B, P, G, rate, R=None):
    """Prop. 1 (optimal R unless given) and the gain of (10)."""
    if R is None:
        R = np.linalg.solve(B.T @ M @ B, B.T @ M @ P @ G)
    S = _sqrtm_psd(M)
    return float(np.linalg.norm(S @ (B @ R - P @ G), 2) / rate), R


def _input_factor(K, M):
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    Sinv = (V / np.sqrt(np.maximum(w, 1e-300))) @ V.T
    return float(np.linalg.norm(K @ Sinv, 2))


def _lqr_ct(A, B, C, weight=10.0):
    import scipy.linalg as la

    Qx = float(weight) * (C.T @ C) + 1e-6 * np.eye(A.shape[0])
    X = la.solve_continuous_are(A, B, Qx, np.eye(B.shape[1]))
    return -(B.T @ X)


def _solve(prob, var):
    import cvxpy as cp

    for s in [s for s in ("CLARABEL", "SCS") if s in cp.installed_solvers()]:
        try:
            prob.solve(solver=s)
        except Exception:  # solver failure: try the next one
            continue
        if prob.status in ("optimal", "optimal_inaccurate") and var.value is not None:
            return 0.5 * (var.value + var.value.T)
    return None


def _with_margins(M, Acl, C, rate):
    """``M`` plus a multiple of N that repairs (4) and (5) when a solver missed them by a
    little: Acl^T N + N Acl + 2 rate N = -I has a solution N > 0, since ``rate`` is below the
    stability margin, so M + v N gains v I in (5) and at least v min eig(N) in (4)
    [elementary]. At a rate at or above the margin there is no such N, and ``M`` is returned as it
    is. Near the stability margin whether a solver ends just inside or just outside
    depends on the processor, and without the repair so does the set of rates that count."""
    import scipy.linalg as la

    n = Acl.shape[0]
    M = 0.5 * (M + M.T)
    if not rate < _stability_margin(Acl, "continuous"):
        return M
    As = Acl + rate * np.eye(n)
    N = la.solve_continuous_lyapunov(As.T, -np.eye(n))
    N = 0.5 * (N + N.T)
    low = float(np.linalg.eigvalsh(N)[0])
    if not low > 0:  # rounding, at the stability margin
        return M
    miss5 = float(np.linalg.eigvalsh(As.T @ M + M @ As)[-1])
    miss4 = float(-np.linalg.eigvalsh(M - C.T @ C)[0])
    return M + max(miss5, miss4 / low, 0.0) * N


def _design_sdp_primal(Acl, C, Y, rate, K, input_gain, margin):
    """K and R given: minimise t with Y^T M Y <= t I, (4), (5) in M (linear)."""
    import cvxpy as cp

    n = Acl.shape[0]
    M = cp.Variable((n, n), symmetric=True)
    t = cp.Variable()
    q = Y.shape[1]
    cons = [
        M - C.T @ C >> margin * np.eye(n),
        Acl.T @ M + M @ Acl + 2 * rate * M << -margin * np.eye(n),
        Y.T @ M @ Y << t * np.eye(q),
    ]
    if input_gain is not None:  # K M^{-1} K^T <= g^2 I  <=>  [[g^2 I, K], [K^T, M]] >= 0
        m = K.shape[0]
        cons.append(cp.bmat([[float(input_gain) ** 2 * np.eye(m), K], [K.T, M]]) >> 0)
    Mv = _solve(cp.Problem(cp.Minimize(t), cons), M)
    if Mv is None:
        return None
    if input_gain is None:  # the repair could break the bound on the input gain
        Mv = _with_margins(Mv, Acl, C, rate)
    return Mv, K


def _design_sdp(A, B, C, P, G, rate, K=None, input_gain=None, margin=1e-7, R=None):
    import cvxpy as cp

    n, m = B.shape
    q = G.shape[1]
    if K is not None and R is not None:  # both fixed: the problem is linear in M itself
        return _design_sdp_primal(A + B @ K, C, B @ R - P @ G, rate, K, input_gain, margin)
    Mb = cp.Variable((n, n), symmetric=True)
    R = cp.Variable((m, q)) if R is None else R  # a given R stays fixed
    t = cp.Variable()
    Kb = cp.Variable((m, n)) if K is None else K @ Mb
    k = C.shape[0]
    eps = margin
    y = B @ R - P @ G
    cons = [
        cp.bmat([[Mb, Mb @ C.T], [C @ Mb, np.eye(k)]]) >> 0,  # (6)
        Mb @ A.T + A @ Mb + Kb.T @ B.T + B @ Kb + 2 * rate * Mb << -eps * np.eye(n),  # (7)
        cp.bmat([[t * np.eye(q), y.T], [y, Mb]]) >> 0,
        Mb >> eps * np.eye(n),
    ]
    if input_gain is not None:
        cons.append(cp.bmat([[float(input_gain) ** 2 * np.eye(m), Kb], [Kb.T, Mb]]) >> 0)
    prob = cp.Problem(cp.Minimize(t), cons)
    for s in [s for s in ("CLARABEL", "SCS") if s in cp.installed_solvers()]:
        try:
            prob.solve(solver=s)
        except Exception:  # solver failure: try the next one
            continue
        if prob.status in ("optimal", "optimal_inaccurate") and Mb.value is not None:
            Mbar = 0.5 * (Mb.value + Mb.value.T)
            M = np.linalg.inv(Mbar)
            Kv = (Kb.value if K is None else K @ Mbar) @ M
            return 0.5 * (M + M.T), Kv
    return None


@dataclass(frozen=True, eq=False)
class HierarchicalDesign:
    """A concrete system, an abstract system, a checked simulation function with its
    interface, and how it was found (:func:`simulation_function`).

    ``residuals``: the relative residuals of (8)-(9); ``tried``: ``(rate, gain)`` of every
    rate tried (the smallest gain was kept); ``method``: ``"lyapunov"``, ``"sdp"`` or
    ``"given"``."""

    concrete: Any
    abstract: Any
    function: SimulationFunction
    residuals: dict
    method: str
    tried: tuple = ()

    def as_abstraction(self, nu: float, v0: float = 0.0) -> Abstraction:
        """The :class:`ddma.core.Abstraction` for abstract inputs with
        :math:`\\|\\hat u\\|_\\infty \\le` ``nu`` and initial pairs with :math:`V \\le` ``v0``:
        relation kind ``simulation_function`` (abstract on the left, interface
        :class:`LinearInterface`, Euclidean output distance, precision
        :math:`\\varepsilon = \\max(v_0, \\gamma(\\nu))`, witness the level set
        :math:`\\{V \\le \\varepsilon\\}`), published (`girard2009hierarchical` Thm. 1-2;
        R-0041)."""
        f = self.function
        eps = f.output_bound(nu, v0)
        relation = Relation(
            "simulation_function",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(eps),
            witness=LevelSetWitness(f, eps),
            interface=f.interface,
        )
        assumptions = (
            Assumption(
                "matching",
                "P F = A P + B Q and H = C P (8)-(9), relative residuals "
                + ", ".join(f"{k} {v:.1e}" for k, v in self.residuals.items()),
            ),
            Assumption(
                "certificate",
                "M >= C^T C (4) and (A + BK)^T M + M (A + BK) <= -2 lambda M (5) (checked by "
                f"eigenvalues, relative tolerance {TOL:g}; margins "
                f"{f.certificate.margins[0]:.3g}, {f.certificate.margins[1]:.3g})",
                parameters={"rate": f.rate, "method": self.method},
            ),
            Assumption(
                "abstract_input",
                f"the abstract controller keeps ||u_hat(t)|| <= nu = {nu:g} at all times",
                parameters={"nu": float(nu)},
                certified=False,
            ),
            Assumption(
                "rounding",
                "floating-point rounding in the checks of (4), (5), (8), (9) is not certified",
                certified=False,
            ),
        )
        g_rel = Guarantee(
            RelationHolds(relation),
            assumptions=assumptions,
            sources=(Citation(GP09, "Def. 1, Thm. 1, Thm. 2, Prop. 1"),),
            results=("R-0041",),
            note="quadratic simulation function and linear interface (Girard-Pappas 2009)",
        )
        g_err = Guarantee(
            ErrorBound(
                metric="||y_hat(t) - y(t)||_2 for all t along the joint runs through the interface",
                value=eps,
            ),
            depends_on=(g_rel,),
            sources=(Citation(GP09, "Thm. 1"),),
            results=("R-0041",),
        )
        method = Method(
            "ddma.hierarchical_control",
            sources=(Citation(GP09, "Thm. 2, Prop. 1"),),
            parameters={
                "rate": f.rate,
                "method": self.method,
                "gain": f.gain,
                "nu": float(nu),
                "v0": float(v0),
            },
        )
        s_a, s_c = _common_output_space(self.abstract, self.concrete)
        return Abstraction(s_c, s_a, relation, (g_rel, g_err), method)


def _check_ct(s, name):
    if not isinstance(s, LinearSystem):
        raise TypeError(f"{name} must be a ddma.core.LinearSystem")
    if not is_continuous_time(s.time):
        raise ValueError(
            f"{name}: girard2009hierarchical is stated in continuous time; for discrete time "
            "with disturbances use ddma.methods.reduced_control (R-0038)"
        )
    if np.any(s.D) or np.any(s.c) or s.E.shape[1]:
        raise ValueError(f"{name}: no feedthrough, affine term or disturbance (source: y = Cx)")


def simulation_function(
    concrete,
    abstract,
    P,
    Q=None,
    *,
    K=None,
    M=None,
    rate=None,
    R=None,
    method: str = "lyapunov",
    rates=None,
    lqr_weight: float = 10.0,
    input_gain: float | None = None,
) -> HierarchicalDesign:
    """A simulation function of ``abstract`` by ``concrete`` and its interface
    (`girard2009hierarchical` Thm. 2), both continuous-time :class:`~ddma.core.LinearSystem`.

    ``P`` (n, r), ``Q`` (m, r; default 0) must satisfy (8)-(9) (checked, relative tolerance
    1e-7; :func:`abstract_system` builds such a pair). ``R``: given, or Prop. 1's optimum.

    - ``M`` and ``rate`` given (with ``K``): checked and used (``method`` ``"given"``);
    - ``method="lyapunov"``: ``K`` given or a continuous-time LQR gain (output weight
      ``lqr_weight``); :math:`M` by one Lyapunov equation at each rate of ``rates`` (default:
      10 rates spread in the admissible interval of :math:`A + BK`);
    - ``method="sdp"`` (CVXPY): the joint SDP of the module docstring at each rate; ``K``
      free or given; optional ``input_gain`` bound on :math:`\\|K\\sqrt{M^{-1}}\\|`. Without this
      bound the gain is never above the one of the Lyapunov equation with the same ``K``.

    The smallest gain over the rates is kept; every candidate is re-checked by
    :func:`ddma.numerics.certificates.check_quadratic_decay` (eigenvalues) after Prop. 1 sets
    ``R``."""
    _check_ct(concrete, "concrete")
    _check_ct(abstract, "abstract")
    A, B, C = concrete.A, concrete.B, concrete.C
    F, G, H = abstract.A, abstract.B, abstract.C
    n, m = B.shape
    r = F.shape[0]

    def _mat(X, shape, name):
        X = np.atleast_2d(np.asarray(X, float))
        if X.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, not {X.shape}")
        return X

    P = _mat(P, (n, r), "P")
    Q = np.zeros((m, r)) if Q is None else _mat(Q, (m, r), "Q")
    res = matching_residuals(A, B, C, F, G, H, P, Q)
    if max(res.values()) > 1e-7:
        raise ValueError(f"(8)-(9) do not hold: relative residuals {res}")
    R_given = None if R is None else _mat(R, (m, G.shape[1]), "R")
    if K is not None:
        K = _mat(K, (m, n), "K")
    if input_gain is not None and method != "sdp" and M is None:
        raise ValueError("input_gain is enforced only by method='sdp'")

    def build(Kc, Mc, lam, how):
        if not lam > 0:
            raise ValueError("the decay rate lambda must be positive (Thm. 2)")
        ok, margins = check_quadratic_decay(Mc, A + B @ Kc, C, lam, "continuous")
        if not ok:
            return None
        cert = QuadraticCertificate(0.5 * (Mc + Mc.T), lam, "continuous", how, margins)
        gain, Rc = _gain_and_R(cert.M, B, P, G, lam, R_given)
        itf = LinearInterface(Rc, Q, Kc, P)
        return SimulationFunction(cert, itf, gain, _input_factor(Kc, cert.M))

    if M is not None:
        if K is None or rate is None:
            raise ValueError("a given M needs K and rate too")
        f = build(K, np.asarray(M, float), float(rate), "given")
        if f is not None and input_gain is not None and f.input_factor > input_gain:
            raise CertificateError("the given (K, M) exceeds input_gain")
        if f is None:
            raise CertificateError("the given (K, M, rate) fails (4)-(5)")
        return HierarchicalDesign(concrete, abstract, f, res, "given", ((float(rate), f.gain),))

    if method == "lyapunov":
        Kc = _lqr_ct(A, B, C, lqr_weight) if K is None else K
        marg = _stability_margin(A + B @ Kc, "continuous")
        if marg <= 0:
            raise CertificateError("A + BK is not Hurwitz")
    elif method == "sdp":
        if not sdp_available():
            raise ImportError(
                "method='sdp' needs CVXPY with Clarabel or SCS: pip install ddma[sdp]"
            )
        if K is not None:
            marg = _stability_margin(A + B @ K, "continuous")
            if marg <= 0:
                raise CertificateError("A + BK is not Hurwitz")
        else:
            marg = None
    else:
        raise ValueError("method must be 'lyapunov' or 'sdp'")
    if rate is not None:
        rates = [float(rate)]
    if rates is not None and any(not float(x) > 0 for x in rates):
        raise ValueError("every rate must be positive (Thm. 2: lambda > 0)")
    elif rates is None:
        if marg is None:
            raise ValueError("method='sdp' with a free K needs rate or rates")
        rates = list(marg * np.linspace(0.1, 0.95, 10))
    best, tried = None, []
    for lam in rates:
        lam = float(lam)
        if method == "lyapunov":
            try:
                cert = quadratic_decay_certificate(A + B @ Kc, C, lam, "continuous", "lyapunov")
            except CertificateError:
                continue
            f = build(Kc, cert.M, lam, "lyapunov")
        else:
            out = _design_sdp(A, B, C, P, G, lam, K=K, input_gain=input_gain, R=R_given)
            Kv = K if out is None else out[1]
            f = None if out is None else build(Kv, out[0], lam, "sdp")
            if input_gain is None and Kv is not None:  # what follows could break that bound
                if f is None and out is not None:
                    # missed by a little, which depends on the machine: repair, then check again
                    f = build(Kv, _with_margins(out[0], A + B @ Kv, C, lam), lam, "sdp")
                # the Lyapunov equation solves the same constraints, so the solver should not end
                # above it. Near the stability margin it can, or fail, on some machines
                try:
                    cert = quadratic_decay_certificate(A + B @ Kv, C, lam, "continuous", "lyapunov")
                    simple = build(Kv, cert.M, lam, "lyapunov")
                except CertificateError:
                    simple = None
                if simple is not None and (f is None or simple.gain < f.gain):
                    f = simple
        if f is None:
            continue
        tried.append((lam, f.gain))
        if best is None or f.gain < best.gain:
            best = f
    if best is None:
        raise CertificateError("no rate gave a checked simulation function")
    return HierarchicalDesign(concrete, abstract, best, res, method, tuple(tried))


def simulate(design: HierarchicalDesign, x0, x_hat0, u_hat, t_end: float, *, n_eval=2001):
    """Joint run of the abstract system and of the concrete system through the interface
    ((3) of `girard2009hierarchical`), with the abstract input ``u_hat(t, x_hat)`` (a callable
    returning a (q,) array). Integrated with :func:`scipy.integrate.solve_ivp` (RK45,
    rtol 1e-9, atol 1e-11; numerical, for illustration and tests). Returns a dict with
    ``t``, ``x``, ``x_hat``, ``u`` (concrete inputs), ``u_hat``, ``y``, ``y_hat``, ``V``."""
    from scipy.integrate import solve_ivp

    if not float(t_end) > 0:
        raise ValueError("t_end must be positive")
    c, a, f = design.concrete, design.abstract, design.function
    A, B, C, F, G, H = c.A, c.B, c.C, a.A, a.B, a.C
    n = A.shape[0]
    itf = f.interface

    def rhs(t, s):
        x, xh = s[:n], s[n:]
        v = np.atleast_1d(u_hat(t, xh))
        u = itf.concrete_inputs(x, xh, v)
        return np.concatenate([A @ x + B @ u, F @ xh + G @ v])

    T = np.linspace(0.0, float(t_end), int(n_eval))
    sol = solve_ivp(
        rhs,
        (0.0, float(t_end)),
        np.concatenate([np.ravel(x0), np.ravel(x_hat0)]).astype(float),
        t_eval=T,
        rtol=1e-9,
        atol=1e-11,
        max_step=float(t_end) / 500,
    )
    X, Xh = sol.y[:n].T, sol.y[n:].T
    V_ = np.array([np.atleast_1d(u_hat(t, xh)) for t, xh in zip(sol.t, Xh)])
    U = np.array([itf.concrete_inputs(x, xh, v) for x, xh, v in zip(X, Xh, V_)])
    return {
        "t": sol.t,
        "x": X,
        "x_hat": Xh,
        "u": U,
        "u_hat": V_,
        "y": X @ C.T,
        "y_hat": Xh @ H.T,
        "V": np.array([f.value(x, xh) for x, xh in zip(X, Xh)]),
    }


# ----------------------------------------------------------------------------- discrete-time use


def invariant_reduction(plant, order: int, u_ref, w_ref=None, select: str = "dominant"):
    """A :class:`ddma.methods.reduced_control.ReducedModel` from the abstraction map of
    `girard2009hierarchical` Sec. 4.3 (an :math:`A`-invariant subspace complementing
    :math:`\\ker C`, :func:`invariant_abstraction_map`; Thm. 4 with :math:`Q = 0`) instead of
    balanced truncation, for the discrete-time measured scheme of R-0038
    (:func:`ddma.methods.reduced_control.control_through_reduction_measured`, argument ``model``).

    In deviation coordinates around the steady state :math:`x_s` at ``u_ref``, ``w_ref``:
    :math:`\\hat x^+ = F \\hat x + \\Pi B (u - u_{ref})`, :math:`\\hat y = H \\hat x + C x_s`,
    paired by :math:`\\hat x_0 = \\Pi (x_0 - x_s)`, lifting basis :math:`P` (the interface uses
    :math:`x - P\\hat x - x_s`). The source's second abstract input :math:`E x` (through
    :math:`\\Pi A D`) is not measured by the controller and is left out: R-0038's exact error
    ranges account for everything the reduced model misses, so no matching condition is
    needed there (R-0038 page)."""
    from .reduced_control import ReducedModel, _check_plant, steady_state

    _check_plant(plant)
    n = plant.A.shape[0]
    u_ref = np.atleast_1d(np.asarray(u_ref, float))
    xs = steady_state(plant, u_ref, w_ref)
    P = invariant_abstraction_map(
        plant.A, plant.C, order, B=plant.B, select=select, time="discrete"
    )
    dev = LinearSystem(
        A=plant.A,
        B=plant.B,
        C=plant.C,
        state_space=Box(np.full(n, -np.inf), np.full(n, np.inf)),
        input_space=plant.input_space,
        time=plant.time,
    )
    am = abstract_system(dev, P, compress=False)
    k = int(order)
    Bh = am.Pi @ plant.B
    reduced = LinearSystem(
        A=am.F,
        B=Bh,
        c=-(Bh @ u_ref),
        C=am.H,
        state_space=Box(np.full(k, -np.inf), np.full(k, np.inf)),
        input_space=plant.input_space,
        time=plant.time,
        name=(plant.name + " " if plant.name else "") + f"(invariant subspace, k={k})",
    )
    return ReducedModel(
        plant=plant,
        system=reduced,
        M=am.Pi.copy(),
        m=-(am.Pi @ xs),
        y_offset=plant.C @ xs,
        order=k,
        method="A-invariant abstraction map (girard2009hierarchical Sec. 4.3, Thm. 4)",
        truncation=None,
        reference={"x_s": xs, "u_ref": u_ref, "w_ref": w_ref, "P": P, "abstraction_map": am},
    )
