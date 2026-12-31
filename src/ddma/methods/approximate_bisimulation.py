"""Approximate bisimulation of constrained linear systems through bisimulation functions
(Girard and Pappas 2007).

Two linear systems with inputs constrained to boxes and initial states in boxes,

.. math::

   \\Delta_i:\\quad \\dot x_i = A_i x_i + B_i u_i \\ (\\text{or } x_i^+ = A_i x_i + B_i u_i),
   \\quad y_i = C_i x_i, \\quad u_i \\in U_i, \\ x_i(0) \\in X_{0,i}, \\qquad i = 1, 2,

with the same number of outputs. The inputs are *internal* (disturbances, not chosen by a
controller): each system's input is part of its non-determinism. A **bisimulation function**
(`girard2007approximation` preprint Def. 7.6, `girard2007constrained` Def. 2.6)
bounds the output distance and does not increase along matched evolutions; its level set at
:math:`\\delta` is a :math:`\\delta`-approximate bisimulation relation (Thm. 2.8), and if every
initial state of each system is :math:`\\delta`-close to one of the other the systems are
approximately bisimilar with precision :math:`\\delta` (Thm. 2.9): every output trajectory of
one is within :math:`\\delta` (Euclidean norm) of an output trajectory of the other at every
time of the matched transitions (Thm. 2.5; with a shared input, at all times), so
:math:`\\mathrm{Reach}(\\Delta_1) \\subseteq \\mathrm{Reach}(\\Delta_2) \\oplus \\delta B` and
conversely.

Method (continuous time; `girard2007constrained` Thm. 4.6, Thm. 2.9, Thm. 5.3, Alg. 5.4)
----------------------------------------------------------------------------------------

Joint state :math:`z = (x_1, x_2)`, :math:`A = \\operatorname{diag}(A_1, A_2)`,
:math:`C = [C_1, -C_2]`. The **truncated quadratic** function
:math:`V(z) = \\max(\\|z\\|_M, \\alpha)` is a bisimulation function when

.. math::

   M \\succeq C^\\top C, \\qquad A^\\top M + M A + 2 \\lambda M \\preceq 0, \\qquad
   \\alpha \\ge \\frac{1}{\\lambda} \\max\\Big(
   \\sup_{u_1} \\inf_{u_2} \\|B_1 u_1 + B_2 u_2\\|_M,\\
   \\sup_{u_2} \\inf_{u_1} \\|B_1 u_1 + B_2 u_2\\|_M\\Big)

with :math:`B_1 = [B_1; 0]`, :math:`B_2 = [0; B_2]` stacked. The paper's conditions
(4.17)-(4.18) take :math:`\\sup_{x^\\top M x = 1} \\sup_{u_1} \\inf_{u_2} x^\\top M (\\cdot)`;
ddma's right-hand side is at least as large (swap :math:`\\sup_x` and :math:`\\inf_{u_2}`,
then Cauchy-Schwarz in the :math:`M` semi-inner product) [elementary], and computable: the
inner infimum is a bounded least-squares problem and the outer supremum of a convex
function over a box sits at a vertex. With the **same input** on both sides
(``matching="same_input"``, :math:`U_2 = U_1`) the bound is
:math:`\\frac{1}{\\lambda}\\sup_u \\|(B_1 + B_2) u\\|_M`; for a projection
(:math:`B_2 = H B_1`) this is exactly the paper's :math:`\\alpha_s` of (5.4).

The precision is :math:`\\delta = \\max(\\alpha, \\beta)` with :math:`\\beta` the value of the
initial-state game :math:`\\max(\\sup_{x_1} \\inf_{x_2} \\|z\\|_M, \\sup_{x_2} \\inf_{x_1}
\\|z\\|_M)` (Thm. 2.9), or for a projection with paired initial states
:math:`x_2 = H x_1` the paper's :math:`\\beta_s = \\sup_{x_1 \\in X_{0,1}} \\|(x_1, H
x_1)\\|_M` (5.5).

The projection of `girard2007constrained` (5.1): :math:`A_2 = H A_1 H^+`,
:math:`B_2 = H B_1`, :math:`C_2 = C_1 H^+`, :math:`U_2 = U_1`, :math:`X_{0,2} = H X_{0,1}`
(:func:`projection`). :math:`H` is chosen by ddma's reading of the paper's heuristic (an
invariant subspace of :math:`A_1`, ``basis="modal"``: the modes of largest input-output
weight), by the modes with the largest real part (``basis="dominant"``,
`girard2007approximation` Sec. 8.2), by balanced truncation (``basis="balanced"``, which the
paper reports to do worse), or given.

Discrete time [elementary analogue, not in the source]
------------------------------------------------------

With :math:`A^\\top M A \\preceq \\rho^2 M` (:math:`\\rho < 1`) and
:math:`\\alpha \\ge \\frac{1}{1 - \\rho} \\sup_{u_1}\\inf_{u_2} \\|B_1 u_1 + B_2 u_2\\|_M`
(and the symmetric term), :math:`V = \\max(\\|z\\|_M, \\alpha)` does not increase over one
matched step: :math:`\\|z^+\\|_M \\le \\rho \\|z\\|_M + (1 - \\rho) \\alpha \\le V(z)` by the
triangle inequality. The rest is as in continuous time (Thm. 2.8, 2.9 are stated for any
metric transition system).

Scope and status
----------------

- Asymptotically stable :math:`A_1`, :math:`A_2` only. The paper's Sec. 4.3 (unstable parts
  related by an exact bisimulation) is not implemented yet.
- No feedthrough, no affine term, no separate disturbance input (put disturbances in
  :math:`B` and :math:`U`: all inputs are internal here).
- Certificates come from :mod:`ddma.numerics.certificates` (Lyapunov equation or SDP) and are
  checked independently; floating-point rounding is not certified (an uncertified assumption on
  every guarantee).
- Continuous time: published (`girard2007constrained` Thm. 4.6, 2.8, 2.9, 5.3; theory
  register R-0040). The minimax bound on :math:`\\alpha` for two different input sets and the
  discrete-time analogue are ddma's [elementary] steps, written out on the method page.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..core.certificate.decrease import Decrease
from ..core.geometry.sets import Box, same_set
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, ErrorBound, Guarantee, RelationHolds
from ..core.relation.relations import Distance, Precision, Relation, SameInput
from ..core.system.statespace import LinearSystem
from ..core.system.timedomain import is_continuous_time
from ..numerics.certificates import (
    TOL,
    CertificateError,
    QuadraticCertificate,
    _stability_margin,
    check_quadratic_decay,
    quadratic_decay_certificate,
)

__all__ = [
    "BisimulationFunction",
    "ApproximateBisimulation",
    "Projection",
    "LevelSetWitness",
    "bisimulation_function",
    "initial_precision",
    "approximate_bisimulation",
    "projection",
    "projection_bisimulation",
    "spectral_projection",
    "max_quadratic_on_box",
]

GP07 = "girard2007constrained"
GP07TAC = "girard2007approximation"
#: largest number of box vertices enumerated exactly (beyond it a sound upper bound is used)
MAX_VERTICES = 1 << 14


# ----------------------------------------------------------------------------- helpers


def _time(system) -> str:
    return "continuous" if is_continuous_time(system.time) else "discrete"


def _check_system(s, name):
    if not isinstance(s, LinearSystem):
        raise TypeError(f"{name} must be a ddma.core.LinearSystem")
    if np.any(s.D):
        raise ValueError(f"{name} has a feedthrough D != 0: not supported (Girard-Pappas: y = Cx)")
    if np.any(s.c):
        raise ValueError(f"{name} has an affine term c != 0: not supported")
    if s.E.shape[1]:
        raise ValueError(
            f"{name} has a disturbance input E: put disturbances in B and U (all inputs are "
            "internal here)"
        )


def _box(S, name) -> Box:
    if isinstance(S, Box) and np.all(np.isfinite(S.lo)) and np.all(np.isfinite(S.hi)):
        return S
    raise ValueError(f"{name} must be a bounded ddma.core.Box")


def _vertices(box: Box, max_vertices: int = MAX_VERTICES):
    """The vertices of a box over its non-degenerate coordinates (rows), or None when there
    are more than ``max_vertices``."""
    lo, hi = np.asarray(box.lo, float), np.asarray(box.hi, float)
    free = np.flatnonzero(hi > lo)
    if 2 ** len(free) > max_vertices:
        return None
    out = np.tile(lo, (2 ** len(free), 1))
    for i, bits in enumerate(itertools.product((0, 1), repeat=len(free))):
        out[i, free] = np.where(np.array(bits, bool), hi[free], lo[free])
    return out


def max_quadratic_on_box(Q, box: Box, max_vertices: int = MAX_VERTICES) -> tuple:
    """:math:`\\max_{x \\in \\text{box}} x^\\top Q x` for a positive semidefinite :math:`Q`:
    ``(value, exact)``. A convex function on a box is largest at a vertex, so the value is
    exact when the non-degenerate coordinates have at most ``max_vertices`` vertices.
    Otherwise a sound upper bound [elementary]: with :math:`x = c + R s`,
    :math:`s \\in [-1, 1]^k`, :math:`x^\\top Q x \\le c^\\top Q c + 2 \\|R Q c\\|_1 +
    \\min(k\\,\\lambda_{\\max}(R Q R), \\sum_{ij} |(R Q R)_{ij}|)`."""
    Q = (np.asarray(Q, float) + np.asarray(Q, float).T) / 2
    V = _vertices(box, max_vertices)
    if V is not None:
        return float(np.max(np.einsum("ij,jk,ik->i", V, Q, V))), True
    c = (box.lo + box.hi) / 2
    r = (box.hi - box.lo) / 2
    free = np.flatnonzero(r > 0)
    R = r[free]
    P = Q[np.ix_(free, free)] * np.outer(R, R)
    lin = 2 * np.sum(np.abs(R * (Q[free] @ c)))
    quad = min(len(free) * max(np.linalg.eigvalsh(P)[-1], 0.0), np.sum(np.abs(P)))
    return float(c @ Q @ c + lin + quad), False


def _min_point_box(L, b, box: Box) -> np.ndarray:
    """A feasible point of the box near :math:`\\arg\\min_{v \\in box} \\|L v + b\\|_2`
    (bounded least squares, clipped into the box)."""
    lo, hi = np.asarray(box.lo, float), np.asarray(box.hi, float)
    free = hi > lo
    v = lo.copy()
    if np.any(free):
        from scipy.optimize import lsq_linear

        b2 = b + L[:, ~free] @ lo[~free]
        res = lsq_linear(L[:, free], -b2, bounds=(lo[free], hi[free]), method="bvls")
        v[free] = np.clip(res.x, lo[free], hi[free])
    return v


def _mnorm(M, w) -> float:
    return float(np.sqrt(max(float(w @ M @ w), 0.0)))


def _sup_inf(M, L, P1, P2, U1: Box, U2: Box) -> float:
    """Upper bound of :math:`\\sup_{u_1 \\in U_1} \\inf_{u_2 \\in U_2} \\|P_1 u_1 + P_2
    u_2\\|_M`: the outer supremum over the vertices of :math:`U_1` (a convex function of
    :math:`u_1`), the inner infimum at a feasible point (so an upper bound), with the norm
    evaluated with :math:`M` itself (``L`` is only used to find the point)."""
    V = _vertices(U1)
    if V is None:
        raise ValueError("too many input vertices to enumerate")
    LP1, LP2 = L @ P1, L @ P2
    best = 0.0
    for u1 in V:
        u2 = _min_point_box(LP2, LP1 @ u1, U2)
        best = max(best, _mnorm(M, P1 @ u1 + P2 @ u2))
    return best


# ----------------------------------------------------------------------------- records


@dataclass(frozen=True)
class LevelSetWitness:
    """The relation :math:`\\{(x_1, x_2) : V(x_1, x_2) \\le \\delta\\}` of a bisimulation
    function :math:`V` (`girard2007constrained` Thm. 2.8)."""

    function: Any
    delta: float
    name: str = field(default="level_set", init=False)

    def contains(self, x_c, x_a) -> bool:
        """True if :math:`V(x_c, x_a) \\le \\delta` (with the relative tolerance of
        :data:`ddma.numerics.certificates.TOL`)."""
        return bool(self.function.value(x_c, x_a) <= self.delta * (1 + TOL))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "witness",
            "name": self.name,
            "delta": float(self.delta),
            "function": self.function.to_dict(),
        }


@dataclass(frozen=True, eq=False)
class BisimulationFunction:
    """:math:`V(x_1, x_2) = \\max(\\|(x_1, x_2)\\|_M, \\alpha)`, a bisimulation function
    between two linear systems (`girard2007constrained` (4.11), Thm. 4.6; discrete time:
    ddma's analogue, see the module).

    - ``certificate``: the checked :math:`M` and rate
      (:class:`ddma.numerics.certificates.QuadraticCertificate`);
    - ``alpha``: :math:`\\alpha`;
    - ``n1``, ``n2``: state dimensions;
    - ``matching``: ``"game"`` (each input answered by some input of the other system) or
      ``"same_input"`` (both systems get the same input);
    - ``alpha_parts``: the two input terms before the division by :math:`\\lambda` (or
      :math:`1 - \\rho`).
    """

    certificate: QuadraticCertificate
    alpha: float
    n1: int
    n2: int
    matching: str
    alpha_parts: tuple = ()

    @property
    def M(self) -> np.ndarray:
        """The matrix :math:`M` of the joint state."""
        return self.certificate.M

    def value(self, x1, x2) -> float:
        """:math:`V(x_1, x_2)`."""
        z = np.concatenate([np.ravel(x1), np.ravel(x2)])
        return float(max(np.sqrt(max(_squares(self.certificate, z[None])[0], 0.0)), self.alpha))

    def decrease(self) -> Decrease:
        """A bisimulation function never grows when each input is answered by the right one: the
        inequality with :math:`\\kappa = 1` (discrete time) or 0 (continuous time) and nothing
        added, as the record shared by all certificate functions (:class:`ddma.core.Decrease`,
        R-0295)."""
        if self.certificate.time == "discrete":
            return Decrease(1.0)
        return Decrease(0.0, time="continuous")

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "bisimulation_function",
            "form": "truncated_quadratic",
            "certificate": self.certificate.to_dict(),
            "alpha": float(self.alpha),
            "n1": self.n1,
            "n2": self.n2,
            "matching": self.matching,
        }


def _joint(sys1, sys2):
    n1, n2 = sys1.A.shape[0], sys2.A.shape[0]
    A = np.block([[sys1.A, np.zeros((n1, n2))], [np.zeros((n2, n1)), sys2.A]])
    C = np.hstack([sys1.C, -sys2.C])
    P1 = np.vstack([sys1.B, np.zeros((n2, sys1.B.shape[1]))])
    P2 = np.vstack([np.zeros((n1, sys2.B.shape[1])), sys2.B])
    return A, C, P1, P2


def _squares(cert, Z) -> np.ndarray:
    """z^T M z for the rows z of ``Z``. A certificate found on the pairs (x, H x) keeps its parts
    ``(N, P, H)``, z^T M z = x_1^T N x_1 + e^T P e with e = x_2 - H x_1: near the pairs the entries
    of M cancel, the parts do not."""
    parts = cert.info.get("pair_parts")
    if parts is None:
        return np.einsum("ij,jk,ik->i", Z, cert.M, Z)
    N, P, H = parts
    x = Z[:, : len(N)]
    e = Z[:, len(N) :] - x @ H.T
    return np.einsum("ij,jk,ik->i", x, N, x) + np.einsum("ij,jk,ik->i", e, P, e)


def _alpha(cert, P1, P2, U1, U2, matching, time):
    L = cert.factor()
    if matching == "same_input":
        V = _vertices(U1)
        if V is None:
            raise ValueError("too many input vertices to enumerate")
        W = (P1 + P2) @ V.T
        a = float(np.sqrt(max(np.max(_squares(cert, W.T)), 0.0)))
        parts = (a, a)
    else:
        M = cert.M
        parts = (_sup_inf(M, L, P1, P2, U1, U2), _sup_inf(M, L, P2, P1, U2, U1))
    div = cert.rate if time == "continuous" else 1.0 - cert.rate
    div *= 1.0 - cert.info.get("pair_coupling", 0.0)
    if time == "continuous" and cert.rate == 0:
        # rate 0 (continuous time): a pure quadratic V needs both input terms to vanish,
        # i.e. ker(M) + B_1 U_1 = ker(M) - B_2 U_2 (girard2007constrained Thm. 4.2, (4.7))
        # the norms are square roots of rounded quadratic forms (rounding ~1e-8 relative):
        # compare at 1e-7 relative; with no decay this slack is not absorbed (an
        # uncertified rounding step, listed on the guarantee)
        scale = float(np.linalg.norm(L @ np.hstack([P1, P2]), 2))
        scale *= max(1.0, np.max(np.abs(np.r_[U1.lo, U1.hi, U2.lo, U2.hi])))
        if max(parts) > 1e-7 * max(scale, 1e-300):
            raise CertificateError(
                "rate 0 needs both input terms to vanish (girard2007constrained Thm. 4.2, (4.7))"
            )
        return 0.0, parts
    return max(parts) / div, parts


def bisimulation_function(
    sys1,
    sys2,
    U1=None,
    U2=None,
    rate: float | None = None,
    method: str = "lyapunov",
    matching: str = "game",
    objective: Any = None,
    certificate: QuadraticCertificate | None = None,
    **options,
) -> BisimulationFunction:
    """A truncated quadratic bisimulation function between two stable linear systems
    (see the module).

    - ``U1``, ``U2``: input boxes (default: the systems' input spaces);
    - ``rate``: :math:`\\lambda` (continuous time, in :math:`(0, -\\max\\operatorname{Re}
      \\operatorname{eig} A)`) or :math:`\\rho` (discrete time, between the spectral
      radius and 1); default half way;
    - ``method``: ``"lyapunov"`` or ``"sdp"``
      (:func:`ddma.numerics.certificates.quadratic_decay_certificate`);
    - ``matching``: ``"game"`` or ``"same_input"`` (needs the same input space);
    - ``objective``: passed to the SDP;
    - ``certificate``: a given matrix (checked again), instead of solving.
    """
    _check_system(sys1, "sys1")
    _check_system(sys2, "sys2")
    time = _time(sys1)
    if _time(sys2) != time:
        raise ValueError("both systems must be in continuous time or both in discrete time")
    if sys1.C.shape[0] != sys2.C.shape[0]:
        raise ValueError("the two systems must have the same number of outputs")
    U1 = _box(sys1.input_space if U1 is None else U1, "U1")
    U2 = _box(sys2.input_space if U2 is None else U2, "U2")
    if matching not in ("game", "same_input"):
        raise ValueError("matching must be 'game' or 'same_input'")
    if matching == "same_input":
        if sys1.B.shape[1] != sys2.B.shape[1] or not (
            np.array_equal(U1.lo, U2.lo) and np.array_equal(U1.hi, U2.hi)
        ):
            raise ValueError("matching='same_input' needs the same input box on both sides")
    A, C, P1, P2 = _joint(sys1, sys2)
    if certificate is None:
        m = _stability_margin(A, time, cache=True)
        if time == "continuous" and m <= 0:
            raise CertificateError(
                "both systems must be asymptotically stable (girard2007constrained Sec. 4.1-4.2; "
                "the unstable case of Sec. 4.3 is not implemented)"
            )
        if time == "discrete" and m >= 1:
            raise CertificateError("both systems must be asymptotically stable (Schur)")
        if rate is None:
            rate = m / 2 if time == "continuous" else (1 + m) / 2
        certificate = quadratic_decay_certificate(
            A, C, rate, time=time, method=method, objective=objective, **options
        )
    else:
        from ..numerics.certificates import check_quadratic_decay

        r = float(certificate.rate)
        if certificate.time != time:
            raise CertificateError("the given certificate is for the other time domain")
        if (time == "continuous" and r < 0) or (time == "discrete" and not 0 <= r < 1):
            raise CertificateError(
                "the certificate's rate must be >= 0 (continuous time) or in [0, 1) (discrete time)"
            )
        ok, margins = check_quadratic_decay(certificate.M, A, C, r, time)
        if not ok:
            raise CertificateError(f"the given certificate fails the check (margins {margins})")
    alpha, parts = _alpha(certificate, P1, P2, U1, U2, matching, time)
    return BisimulationFunction(
        certificate, alpha, sys1.A.shape[0], sys2.A.shape[0], matching, parts
    )


def initial_precision(bf: BisimulationFunction, X1, X2=None, pairing=None) -> tuple:
    """The value of the initial-state game of `girard2007constrained` Thm. 2.9 for the
    quadratic part :math:`\\|z\\|_M` of ``bf``: ``(beta, exact)``.

    - With ``pairing`` :math:`H` (and :math:`X_{0,2} = H X_{0,1}`, as for a projection):
      :math:`\\beta = \\sup_{x_1 \\in X_{0,1}} \\|(x_1, H x_1)\\|_M` (the paper's (5.5)),
      which bounds both directions of the game (proof of Thm. 5.3).
    - Without: :math:`\\max(\\sup_{x_1} \\inf_{x_2}, \\sup_{x_2} \\inf_{x_1}) \\|z\\|_M`
      over two boxes; the outer suprema at the vertices (a convex function), the inner
      infima by bounded least squares (each value attained by a feasible point, so an upper
      bound).

    ``exact`` is False when a sound upper bound replaced vertex enumeration
    (:func:`max_quadratic_on_box`).
    """
    X1 = _box(X1, "X1")
    M = bf.M
    if pairing is not None:
        H = np.atleast_2d(np.asarray(pairing, float))
        G = np.vstack([np.eye(bf.n1), H])
        parts = bf.certificate.info.get("pair_parts")
        if parts is None:
            Q = G.T @ M @ G
        else:  # without the cancellation in M, see _squares
            Q = parts[0] + (H - parts[2]).T @ parts[1] @ (H - parts[2])
        val, exact = max_quadratic_on_box(Q, X1)
        return float(np.sqrt(max(val, 0.0))), exact
    X2 = _box(X2, "X2")
    L = bf.certificate.factor()
    L1, L2 = L[:, : bf.n1], L[:, bf.n1 :]
    V1, V2 = _vertices(X1), _vertices(X2)
    if V1 is None or V2 is None:
        raise ValueError(
            "too many initial-state vertices for the game; give a pairing x2 = H x1 instead"
        )
    a = max(_mnorm(M, np.r_[x1, _min_point_box(L2, L1 @ x1, X2)]) for x1 in V1)
    b = max(_mnorm(M, np.r_[_min_point_box(L1, L2 @ x2, X1), x2]) for x2 in V2)
    return float(max(a, b)), True


# ----------------------------------------------------------------------------- result


@dataclass(frozen=True, eq=False)
class ApproximateBisimulation:
    """Two systems, a bisimulation function and the precision it proves.

    - ``sys1``, ``sys2``: the systems (initial sets and input boxes as used);
    - ``function``: the :class:`BisimulationFunction`;
    - ``alpha``, ``beta``: the input term and the initial-state term; ``delta`` = max;
    - ``beta_exact``: False when :math:`\\beta` is a sound upper bound, not the game value;
    - ``pairing``: :math:`H` with :math:`x_2(0) = H x_1(0)` when used;
    - ``tried``: ``(rate, delta)`` of every rate tried (the smallest delta was kept).
    """

    sys1: Any
    sys2: Any
    function: BisimulationFunction
    alpha: float
    beta: float
    beta_exact: bool
    pairing: Any = None
    tried: tuple = ()
    method: str = "lyapunov"
    stable: bool = True

    def is_projection(self, rtol: float = 1e-9) -> bool:
        """True when ``sys2`` is the projection of ``sys1`` by ``pairing`` (5.1):
        :math:`A_2 = H A_1 H^+`, :math:`B_2 = H B_1`, :math:`C_2 = C_1 H^+` (relative
        tolerance ``rtol``), the setting of `girard2007constrained` Thm. 5.3."""
        if self.pairing is None:
            return False
        H = np.atleast_2d(np.asarray(self.pairing, float))
        Hp = np.linalg.pinv(H)
        s1, s2 = self.sys1, self.sys2

        def close(a, b):
            return np.allclose(a, b, rtol=rtol, atol=rtol * max(1.0, np.abs(b).max(initial=0)))

        return close(s2.A, H @ s1.A @ Hp) and close(s2.B, H @ s1.B) and close(s2.C, s1.C @ Hp)

    @property
    def delta(self) -> float:
        """The precision :math:`\\delta = \\max(\\alpha, \\beta)` (Thm. 2.9, 5.3)."""
        return float(max(self.alpha, self.beta))

    @property
    def time(self) -> str:
        """``"continuous"`` or ``"discrete"``."""
        return _time(self.sys1)

    def as_abstraction(self) -> Abstraction:
        """The :class:`ddma.core.Abstraction` of ``sys1`` by ``sys2``: an approximate
        bisimulation (relation kind ``simulation``, two-sided), Euclidean output distance at
        most :math:`\\delta`, witness the level set :math:`\\{V \\le \\delta\\}`, inputs internal
        (no interface; with ``matching="same_input"`` the interface :class:`~ddma.core.SameInput`
        records that the same input drives both). Published (`girard2007constrained` Thm. 4.6,
        2.8, 2.9, 5.3, Alg. 5.4; R-0040) only for the paper's setting: continuous time, a
        projection (:math:`A_2 = H A_1 H^+`, :math:`B_2 = H B_1`, :math:`C_2 = C_1 H^+`) with
        the same input and paired initial states. Every other use (two different input sets
        with ddma's minimax input term, shared inputs between systems that are not a
        projection, discrete time, rate 0) rests on ddma's [elementary] steps (R-0040 page),
        so its guarantee is marked new."""
        bf = self.function
        same = bf.matching == "same_input"
        relation = Relation(
            "simulation",
            left="concrete",
            output_match=Distance(norm="2"),
            precision=Precision(self.delta),
            witness=LevelSetWitness(bf, self.delta),
            interface=SameInput() if same else None,
            two_sided=True,
        )
        assumptions = (
            Assumption(
                "stable",
                "A_1 and A_2 asymptotically stable: "
                + ("checked numerically" if self.stable else "NO (a given certificate was used)"),
                certified=bool(self.stable),
            ),
            Assumption(
                "certificate",
                "M >= C^T C and the decay LMI hold (checked by eigenvalues, relative "
                f"tolerance {TOL:g}; margins {bf.certificate.margins[0]:.3g}, "
                f"{bf.certificate.margins[1]:.3g})",
                parameters={"rate": bf.certificate.rate, "method": bf.certificate.method},
            ),
            Assumption(
                "rounding",
                "floating-point rounding in the certificate check, the input bound and the "
                "initial-state game is not certified",
                certified=False,
            ),
        )
        continuous = self.time == "continuous"
        paper = continuous and same and self.is_projection() and bf.certificate.rate > 0
        if continuous:
            sources = (
                Citation(GP07, "Thm. 4.6, Thm. 2.8, Thm. 2.9" + (", Thm. 5.3" if paper else "")),
                Citation(GP07TAC, "preprint Def. 4.22, Def. 7.6, Thm. 7.8, Thm. 7.9"),
            )
            if paper:
                elementary = ""
            elif bf.certificate.rate == 0:
                elementary = "; rate 0 with input terms vanishing to 1e-7 relative (Thm. 4.2)"
            elif same:
                elementary = "; shared input between systems that are not a projection [elementary]"
            else:
                elementary = (
                    "; input term: ddma's minimax upper bound of (4.17)-(4.18) [elementary]"
                )
            status = None if paper else "new_unproven"
            note = "truncated quadratic bisimulation function (Girard-Pappas 2007)" + elementary
        else:
            sources = (Citation(GP07, "Thm. 2.8, Thm. 2.9 (any metric transition system)"),)
            status = "new_unproven"
            note = (
                "discrete-time analogue of girard2007constrained Thm. 4.6 [elementary, not in the "
                "source]: ||z+||_M <= rho ||z||_M + (1 - rho) alpha"
            )
        g_rel = Guarantee(
            RelationHolds(relation),
            assumptions=assumptions,
            sources=sources,
            results=("R-0040",),
            status=status,
            note=note,
        )
        g_err = Guarantee(
            ErrorBound(
                metric="||y_1(t) - y_2(t)||_2 at the times of matched runs (all times with a "
                "shared input)",
                value=self.delta,
            ),
            depends_on=(g_rel,),
            sources=(Citation(GP07, "Thm. 2.5"),),
            note="approximately bisimilar systems have output trajectories within delta",
        )
        method = Method(
            "ddma.approximate_bisimulation",
            sources=(
                Citation(
                    GP07, "Alg. 5.4" if same and self.is_projection() else "Thm. 4.6, Thm. 2.9"
                ),
            ),
            parameters={
                "rate": bf.certificate.rate,
                "method": self.method,
                "matching": bf.matching,
                "alpha": self.alpha,
                "beta": self.beta,
                "time": self.time,
            },
        )
        s1, s2 = _common_output_space(self.sys1, self.sys2)
        return Abstraction(s1, s2, relation, (g_rel, g_err), method)


def _common_output_space(s1, s2):
    """The two systems with one common output set, as the relation compares outputs there:
    kept when they already share one, else both get the whole output space R^p (a linear
    system with a general output matrix carries no output set of its own)."""
    if s1.output_space is not None and s2.output_space is not None:
        if same_set(s1.output_space, s2.output_space):
            return s1, s2
    p = s1.C.shape[0]
    whole = Box(np.full(p, -np.inf), np.full(p, np.inf))
    return (replace(s1, output_space=whole),
            replace(s2, output_space=whole))  # fmt: skip


def _rates(A, time):
    m = _stability_margin(A, time, cache=True)
    fr = np.r_[np.linspace(0.05, 0.95, 10), 0.98, 0.995]
    return list(m * fr) if time == "continuous" else list(m + (1 - m) * fr)


def _precision_objective(P, U, X1, pairing, time, rate):
    """SDP objective: minimise t with every input-vertex term <= (rate or 1 - rate)^2 t and
    every initial-vertex term <= t (the squared delta), when the vertices are few. ``pairing``:
    H for a joint M on (x_1, x_2), None for an M on x_1 alone."""
    VU = _vertices(U)
    VX = _vertices(X1, 4096)
    if VU is None or VX is None:
        return None
    G = np.eye(X1.dim) if pairing is None else np.vstack([np.eye(X1.dim), np.atleast_2d(pairing)])
    k = rate if time == "continuous" else 1.0 - rate

    def objective(M, cp):
        t = cp.Variable(nonneg=True)
        PU = P @ VU.T
        cons = [cp.sum(cp.multiply(PU, M @ PU), axis=0) <= k**2 * t]
        Z = G @ VX.T
        cons += [cp.sum(cp.multiply(Z, M @ Z), axis=0) <= t]
        return t, cons

    return objective


#: share of the precision (squared) given away so that the function is defined for all pairs
_LIFT = 1e-4
#: largest share of the decay that a coupling H A_1 != A_2 H may use up
_MAX_COUPLING = 1e-3
#: largest relative error of the squared precision when it is computed from the entries of M
_MAX_ROUNDING = 1e-2


def _pairs_invariant(sys1, sys2, H, rtol=1e-10) -> bool:
    """True when the pairs (x, H x) are invariant under a shared input: H A_1 = A_2 H and
    H B_1 = B_2 (relative tolerance; a spectral projection satisfies both)."""

    def close(a, b):
        return np.abs(a - b).max(initial=0) <= rtol * max(
            np.linalg.norm(H, 2) * max(np.linalg.norm(sys1.A, 2), np.linalg.norm(sys1.B, 2)), 1e-300
        )

    return close(H @ sys1.A, sys2.A @ H) and close(H @ sys1.B, sys2.B)


def _pair_certificate(sys1, sys2, H, X1, U, rate, time, precision, **options):
    """An SDP certificate found on the pairs (x, H x) only, extended to all pairs (R-0040,
    "Semidefinite program on the pairs"). With e = x_2 - H x_1 and E = C_1 - C_2 H:

    1. N on x_1 alone: N >= E^T E and the decay LMI of A_1 (E scaled to norm 1, so that the
       solver's strict margin is relative to the error, not to 1);
    2. P >= C_2^T C_2 with the decay LMI of A_2 (Lyapunov equation);
    3. z^T M z = (1 + s) x_1^T N x_1 + (1 + 1/s) e^T P e with s = ``_LIFT``.

    Each block is checked by itself: in the joint check the large second block would hide an
    error of the first. ``info`` holds what the precision needs (same item of R-0040):

    - ``pair_parts``: ((1 + s) N, (1 + 1/s) P, H), to evaluate the function (:func:`_squares`);
    - ``pair_coupling``: the share of the decay (rate, or 1 - rate) that a small
      F = A_2 H - H A_1 != 0 can use up.

    None when E = 0 up to rounding or the coupling is too large (use the joint program)."""
    A1, C1, C2 = np.asarray(sys1.A, float), np.atleast_2d(sys1.C), np.atleast_2d(sys2.C)
    E = C1 - C2 @ H
    size = np.linalg.norm(E, 2)
    if size <= 1e-9 * max(np.linalg.norm(C1, 2), 1e-300):
        return None
    obj = None
    if precision:
        obj = _precision_objective(np.asarray(sys1.B, float), U, X1, None, time, rate)
    on_pairs = quadratic_decay_certificate(
        A1, E / size, rate, time=time, method="sdp", objective=obj, **options
    )
    rest = quadratic_decay_certificate(sys2.A, C2, rate, time=time, method="lyapunov")
    n1, n2 = A1.shape[0], sys2.A.shape[0]
    first = np.hstack([np.eye(n1), np.zeros((n1, n2))])
    e = np.hstack([-H, np.eye(n2)])
    N, P = (1 + _LIFT) * size**2 * on_pairs.M, (1 + 1 / _LIFT) * rest.M
    M = first.T @ N @ first + e.T @ P @ e
    low = np.linalg.eigvalsh(N)[0] - n1 * np.finfo(float).eps * np.linalg.norm(N)
    if low <= 0:
        return None
    F = np.linalg.norm(sys2.A @ H - H @ A1, 2)
    coupling = np.sqrt(np.linalg.norm(P, 2) / low) * F
    coupling /= rate if time == "continuous" else 1.0 - rate
    if coupling > _MAX_COUPLING:
        return None
    A, C, _, _ = _joint(sys1, sys2)
    M = (M + M.T) / 2
    ok, margins = check_quadratic_decay(M, A, C, rate, time)
    if not ok:
        raise CertificateError(f"the extended certificate fails the check (margins {margins})")
    info = {
        **on_pairs.info,
        "pair_margins": tuple(size**2 * m for m in on_pairs.margins),
        "pair_parts": (N, P, H),
        "pair_coupling": float(coupling),
    }
    return QuadraticCertificate(M, rate, time, "sdp", margins, info)


def _function_on_pairs(sys1, sys2, U, X1, pairing, cert):
    """The function of a certificate of :func:`_pair_certificate`, or None when the entries of
    M give another precision than its parts: then M, which is what a reader of the certificate
    gets, does not hold its small part accurately enough."""

    def precision(c):
        bf = bisimulation_function(sys1, sys2, U, U, matching="same_input", certificate=c)
        return bf, max(bf.alpha, initial_precision(bf, X1, pairing=pairing)[0])

    bf, d = precision(cert)
    _, bare = precision(replace(cert, info={}))
    return bf if abs(d**2 - bare**2) <= _MAX_ROUNDING * d**2 else None


def approximate_bisimulation(
    sys1,
    sys2,
    X1=None,
    X2=None,
    U1=None,
    U2=None,
    rate: float | None = None,
    method: str = "lyapunov",
    matching: str = "game",
    pairing=None,
    objective: Any = None,
    rates=None,
    **options,
) -> ApproximateBisimulation:
    """The precision :math:`\\delta` of the approximate bisimulation between two stable
    linear systems that a truncated quadratic bisimulation function proves
    (`girard2007constrained` Thm. 4.6 and 2.9; see the module).

    - ``X1``, ``X2``: initial boxes (default: the systems' initial sets); with ``pairing``
      :math:`H`, ``X2`` is :math:`H X_1` and is not needed;
    - ``rate``: one rate; otherwise every rate of ``rates`` (default 12 spread over the
      admissible interval, denser near its end) is tried and the smallest :math:`\\delta`
      kept (the paper leaves
      :math:`\\lambda` to the user: "the larger :math:`\\lambda_s`, the better", Sec. 5);
    - ``objective``: SDP objective; ``"precision"`` minimises :math:`\\delta` itself when
      the input and initial vertices are few and the inputs are shared; a matrix :math:`G`
      minimises :math:`\\operatorname{tr} G^\\top M G`; default: with a pairing the trace of
      :math:`Q_s = [I\\ H^\\top] M [I; H]`, as the paper suggests (Sec. 5), else the trace of
      :math:`M`. With ``objective`` None or ``"precision"``, a shared input and a pairing with
      :math:`H A_1 = A_2 H`, :math:`H B_1 = B_2`, the SDP is solved on the pairs
      :math:`(x, H x)`, the only ones that occur, and extended to all pairs (R-0040): on all
      pairs the best value need not be attained, and solvers can stop short of it. When
      :math:`C_1 - C_2 H` is so small that rounding would count, all pairs are used.
    """
    U1b = _box(sys1.input_space if U1 is None else U1, "U1")
    U2b = _box(sys2.input_space if U2 is None else U2, "U2")
    X1 = _box(sys1.initial if X1 is None else X1, "X1")
    if pairing is None:
        X2 = _box(sys2.initial if X2 is None else X2, "X2")
    elif X2 is not None:
        raise ValueError("give X2 or pairing, not both: with a pairing H the initial set of "
                         "sys2 is H X1")  # fmt: skip
    A, C, P1, P2 = _joint(sys1, sys2)
    time = _time(sys1)
    m = _stability_margin(A, time, cache=True)
    if (time == "continuous" and m <= 0) or (time == "discrete" and m >= 1):
        raise CertificateError(
            "both systems must be asymptotically stable (girard2007constrained Sec. 4.1-4.2; "
            "the unstable case of Sec. 4.3 is not implemented)"
        )
    if rate is not None:
        candidates = [rate]
    else:
        candidates = list(np.atleast_1d(_rates(A, time) if rates is None else rates))
        if not candidates:
            raise ValueError("rates is empty")
    best, tried = None, []
    on_pairs = (
        method == "sdp"
        and matching == "same_input"
        and pairing is not None
        and options.get("certificate") is None
        and (objective is None or (isinstance(objective, str) and objective == "precision"))
        and _pairs_invariant(sys1, sys2, np.atleast_2d(np.asarray(pairing, float)))
    )
    for r in candidates:
        obj = objective
        if isinstance(objective, str) and objective == "precision":
            obj = None
            if method == "sdp" and matching == "same_input" and pairing is not None:
                obj = _precision_objective(P1 + P2, U1b, X1, pairing, time, r)
        if obj is None and pairing is not None:
            # the paper's objective: the trace of Q_s = [I H^T] M [I; H] (Sec. 5), which does
            # not depend on the basis of the reduced state
            obj = np.vstack([np.eye(X1.dim), np.atleast_2d(np.asarray(pairing, float))])
        try:
            given = None
            if on_pairs:
                given = _pair_certificate(
                    sys1, sys2, np.atleast_2d(np.asarray(pairing, float)), X1, U1b, float(r), time,
                    objective is not None, **options,
                )  # fmt: skip
            if given is not None:
                bf = _function_on_pairs(sys1, sys2, U1b, X1, pairing, given)
                given = None if bf is None else given
            if given is None:
                bf = bisimulation_function(
                    sys1, sys2, U1b, U2b, rate=r, method=method, matching=matching, objective=obj,
                    **options,
                )  # fmt: skip
        except CertificateError:
            tried.append((float(r), float("inf")))
            continue
        beta, exact = initial_precision(bf, X1, X2, pairing=pairing)
        d = max(bf.alpha, beta)
        tried.append((float(r), float(d)))
        if best is None or d < best[0]:
            best = (d, bf, beta, exact)
    if best is None:
        raise CertificateError(f"no certificate for any rate tried: {tried}")
    _, bf, beta, exact = best
    s1 = replace(sys1, initial=X1, input_space=U1b)
    if pairing is not None:
        from .reduction import BoxImage

        X2 = BoxImage(np.atleast_2d(np.asarray(pairing, float)).copy(), X1)
    s2 = replace(sys2, initial=X2, input_space=U2b)
    return ApproximateBisimulation(s1, s2, bf, bf.alpha, beta, exact, pairing, tuple(tried), method)


# ----------------------------------------------------------------------------- projections


@dataclass(frozen=True, eq=False)
class Projection:
    """The projection of `girard2007constrained` (5.1) of a linear system by a surjective
    :math:`H` (``order`` x n): ``reduced`` has :math:`A_2 = H A H^+`, :math:`B_2 = H B`,
    :math:`C_2 = C H^+`, the same input space; ``basis`` says how :math:`H` was chosen."""

    system: Any
    reduced: Any
    H: np.ndarray
    basis: str

    @property
    def order(self) -> int:
        """The reduced state dimension."""
        return int(self.H.shape[0])


def _pair_of(w, i) -> int:
    """Index of the complex conjugate of eigenvalue ``i``."""
    d = np.abs(w - np.conj(w[i]))
    d[i] = np.inf
    return int(np.argmin(d))


def spectral_projection(A, modes) -> np.ndarray:
    """:math:`H` whose rows span the left eigenvectors of the eigenvalues ``modes``
    (indices into ``numpy.linalg.eig(A)``; a complex eigenvalue brings its conjugate), in a
    real basis: the projection on the invariant subspace of those modes along the invariant
    subspace of the others, so that :math:`H A = (H A H^+) H` exactly [elementary]. Needs
    :math:`A` diagonalisable (checked by the condition number of the eigenvector matrix)."""
    A = np.asarray(A, float)
    w, V = np.linalg.eig(A)
    if np.linalg.cond(V) > 1e10:
        raise ValueError("A is not (numerically) diagonalisable: no spectral projection")
    Vinv = np.linalg.inv(V)
    rows, done = [], set()
    for i in modes:
        i = int(i)
        if i in done:
            continue
        if abs(w[i].imag) > 1e-12 * max(1.0, abs(w[i])):
            rows += [Vinv[i].real, Vinv[i].imag]
            done.update({i, _pair_of(w, i)})
        else:
            rows.append(Vinv[i].real)
            done.add(i)
    return np.array(rows)


def _dominant_H(A, order, time):
    """:func:`spectral_projection` on the ``order`` modes with the largest real part
    (continuous time) or modulus (discrete time) (`girard2007constrained` Sec. 5, heuristic;
    `girard2007approximation` Sec. 8.2, "eigenvalues with the largest real part"). A complex
    pair is kept whole, so the order may be one more than asked."""
    w = np.linalg.eigvals(np.asarray(A, float))
    key = w.real if time == "continuous" else np.abs(w)
    chosen, size = [], 0
    for i in np.argsort(-key, kind="stable"):
        if size >= order:
            break
        if i in chosen:
            continue
        chosen.append(int(i))
        size += 1
        if abs(w[i].imag) > 1e-12 * max(1.0, abs(w[i])):
            chosen.append(_pair_of(w, int(i)))
            size += 1
    return spectral_projection(A, chosen)


def _modal_H(A, B, C, order, time):
    """:func:`spectral_projection` on the ``order`` modes with the largest input-output
    weight :math:`\\|C v_i\\|_2 \\, \\|w_i^\\top B\\|_2 / d_i`, with :math:`v_i`,
    :math:`w_i^\\top` the
    right and left eigenvectors and :math:`d_i = |\\operatorname{Re} \\lambda_i|` (continuous
    time) or :math:`1 - |\\lambda_i|` (discrete time): the modes that carry most of the
    input's effect on the output. ddma's reading of the heuristic of
    `girard2007constrained` Sec. 5 ("the invariant subspace ... most likely to minimize
    (5.4) and (5.5)"); with it the paper's heat-rod precisions (Sec. 6.2) are reproduced.
    A complex pair is kept whole."""
    A = np.asarray(A, float)
    w, V = np.linalg.eig(A)
    if np.linalg.cond(V) > 1e10:
        raise ValueError("A is not (numerically) diagonalisable: no spectral projection")
    Vinv = np.linalg.inv(V)
    d = np.abs(w.real) if time == "continuous" else 1.0 - np.abs(w)
    score = np.linalg.norm(np.asarray(C) @ V, axis=0) * np.linalg.norm(Vinv @ np.asarray(B), axis=1)
    score = score / np.maximum(d, 1e-300)
    chosen = []
    for i in np.argsort(-score, kind="stable"):
        if len(chosen) >= order:
            break
        if int(i) not in chosen:
            chosen.append(int(i))
            if abs(w[i].imag) > 1e-12 * max(1.0, abs(w[i])):
                chosen.append(_pair_of(w, int(i)))
    return spectral_projection(A, chosen)


def projection(system, order: int | None = None, basis: Any = "dominant") -> Projection:
    """Project a stable linear system (`girard2007constrained` (5.1)).

    ``basis``: ``"dominant"`` (the invariant subspace of the modes with the largest real
    part, `girard2007approximation` Sec. 8.2), ``"modal"`` (the modes with the largest
    input-output weight, ddma's reading of the heuristic of `girard2007constrained` Sec. 5),
    ``"balanced"`` (balanced truncation,
    :func:`ddma.methods.reduction.balanced_truncation`, :math:`H = W_r^\\top`), or a matrix
    :math:`H`.
    """
    _check_system(system, "system")
    time = _time(system)
    A = np.asarray(system.A, float)
    if isinstance(basis, str):
        if order is None or not 0 < order < A.shape[0]:
            raise ValueError("order must lie between 1 and the state dimension minus 1")
        if basis == "dominant":
            H = _dominant_H(A, order, time)
        elif basis == "modal":
            H = _modal_H(A, system.B, system.C, order, time)
        elif basis == "balanced":
            from .reduction import balanced_truncation

            H = balanced_truncation(system, order).W.T
        else:
            raise ValueError("basis must be 'dominant', 'modal', 'balanced' or a matrix")
        name = basis
    else:
        H = np.atleast_2d(np.asarray(basis, float))
        name = "given"
    if np.linalg.matrix_rank(H) != H.shape[0]:
        raise ValueError("H must be surjective (full row rank)")
    Hp = np.linalg.pinv(H)
    k = H.shape[0]
    reduced = LinearSystem(
        A=H @ A @ Hp,
        B=H @ system.B,
        C=system.C @ Hp,
        state_space=Box(np.full(k, -np.inf), np.full(k, np.inf)),
        input_space=system.input_space,
        output_space=system.output_space,
        time=system.time,
        name=(system.name + " " if system.name else "") + f"(projection, {name}, k={k})",
        input_names=system.input_names,
    )
    return Projection(system, reduced, H, name)


def projection_bisimulation(
    system, order: int | None = None, X0=None, U=None, basis: Any = "dominant", **options
) -> tuple:
    """`girard2007constrained` Algorithm 5.4 (stable case): project ``system``
    (:func:`projection`) and compute the precision of the approximate bisimulation with the
    same input and paired initial states :math:`x_2(0) = H x_1(0)`. Returns
    ``(projection, approximate_bisimulation)``; ``options`` go to
    :func:`approximate_bisimulation` (``method``, ``rate``, ``rates``, ``objective``)."""
    proj = basis if isinstance(basis, Projection) else projection(system, order, basis)
    X0 = _box(system.initial if X0 is None else X0, "X0")
    U = _box(system.input_space if U is None else U, "U")
    ab = approximate_bisimulation(
        system, proj.reduced, X1=X0, U1=U, U2=U, matching="same_input", pairing=proj.H, **options
    )
    return proj, ab
