"""Compositional abstraction of networks of linear systems (Zamani and Arcak 2018).

A network of :math:`N` continuous-time linear subsystems (`zamani2018compositional` Def. 2.1,
(5.1) with no nonlinearity, Remark 5.1)

.. math::

   \\Sigma_i:\\ \\dot x_i = A_i x_i + B_i u_i + D_i w_i,\\quad y_{1i} = C_{1i} x_i,\\quad
   y_{2i} = C_{2i} x_i,

interconnected by a static coupling matrix :math:`M`,
:math:`[w_1; \\dots; w_N] = M [y_{21}; \\dots; y_{2N}]` (Def. 4.1; :func:`interconnect`). The
external outputs :math:`y_{1i}` and inputs :math:`u_i` stay available after the
interconnection; :math:`w_i, y_{2i}` are internal. (Source notation: :math:`\\xi, \\upsilon,
\\omega, \\zeta_1, \\zeta_2` for the trajectories; the coupling matrix is the source's
:math:`M`, its storage-function weight :math:`\\widehat M` is ``Mhat`` here.)

Each subsystem gets an abstraction :math:`\\hat\\Sigma_i` of the same form (possibly of lower
dimension) and a **storage function** from :math:`\\hat\\Sigma_i` to :math:`\\Sigma_i`
(Def. 3.1): :math:`V_i` with :math:`\\alpha_i(\\|y_{1i} - \\hat y_{1i}\\|) \\le V_i` (3.1) and,
for every abstract input some concrete input such that for all internal inputs

.. math::

   \\dot V_i \\le -\\eta_i(V_i) + \\rho_{i}(\\|\\hat u_i\\|) +
   \\begin{bmatrix} W_i w_i - \\hat W_i \\hat w_i \\\\ y_{2i} - H_i \\hat y_{2i}\\end{bmatrix}^\\top
   X_i
   \\begin{bmatrix} W_i w_i - \\hat W_i \\hat w_i \\\\ y_{2i} - H_i \\hat y_{2i}\\end{bmatrix},
   \\qquad X_i^{22} \\preceq 0 \\quad (3.2).

**Composition** (Thm. 4.2, :func:`compose`): if :math:`\\mu_i > 0` and
:math:`\\widehat{\\mathcal M}`
satisfy

.. math::

   \\begin{bmatrix} W M \\\\ I \\end{bmatrix}^\\top X(\\mu_1 X_1, \\dots, \\mu_N X_N)
   \\begin{bmatrix} W M \\\\ I \\end{bmatrix} \\preceq 0 \\quad (4.1), \\qquad
   W M H = \\hat W \\widehat{\\mathcal M} \\quad (4.2),

then :math:`V = \\sum_i \\mu_i V_i` is a simulation function (Def. 3.2) from the network of
abstractions coupled by :math:`\\widehat{\\mathcal M}` to the concrete network. The source
states :math:`\\mu_i \\ge 0`; its proof needs :math:`\\mu_i > 0` (with a zero weight the
:math:`\\bar\\alpha` of the proof is infinite and the statement fails: two uncoupled
subsystems with :math:`\\mu = (1, 0)` satisfy (4.1), (4.2), but :math:`V = V_1` does not
bound the second output; literature-errata 83),
so ddma requires :math:`\\mu_i > 0`.

**Quadratic storage functions of linear subsystems** (Thm. 5.5 with :math:`E = 0`,
:func:`storage_function`): :math:`V_i = (x_i - P_i\\hat x_i)^\\top \\widehat M_i (x_i -
P_i\\hat x_i)` with :math:`\\widehat M_i \\succ 0` is a storage function with the interface
:math:`u_i = K_i(x_i - P_i\\hat x_i) + Q_i\\hat x_i + \\tilde R_i\\hat u_i` (5.10) when

- Assumption 1: :math:`D = ZW` (5.4) and the linear part of (5.5),
  :math:`\\begin{bmatrix} (A + BK)^\\top \\widehat M + \\widehat M(A + BK) + \\hat\\kappa
  \\widehat M - C_2^\\top X^{22} C_2 & \\widehat M Z - C_2^\\top X^{21} \\\\ Z^\\top
  \\widehat M - X^{12} C_2 & -X^{11} \\end{bmatrix} \\preceq 0`, :math:`X^{22} \\preceq 0`;
- (5.8a) :math:`AP = P\\hat A - BQ`, (5.8b) :math:`C_1 P = \\hat C_1`, (5.8c)
  :math:`X^{12} C_2 P = X^{12} H \\hat C_2`, (5.8d) :math:`X^{22} C_2 P = X^{22} H\\hat C_2`,
  (5.8g) :math:`P\\hat D = Z\\hat W`.

Then (proof of Thm. 5.5) :math:`\\alpha_i(r) = a_i r^2` with :math:`a_i =
\\lambda_{\\min}(\\widehat M_i)/\\lambda_{\\max}(C_{1i}^\\top C_{1i})`,
:math:`\\eta_i(s) = (\\hat\\kappa_i - \\pi_i) s` and :math:`\\rho_i(s) = \\|\\sqrt{\\widehat M_i}
(B_i\\tilde R_i - P_i\\hat B_i)\\|^2 s^2/\\pi_i` for any :math:`0 < \\pi_i < \\hat\\kappa_i`;
:math:`\\tilde R_i = (B^\\top\\widehat M B)^{-1} B^\\top \\widehat M P \\hat B` minimises the last
constant (Remark 5.7, (5.15)). When :math:`B_i\\tilde R_i = P_i\\hat B_i` the Young step of the
proof is not needed and :math:`\\eta_i(s) = \\hat\\kappa_i s`, :math:`\\rho_i = 0` [elementary].
The geometric conditions of Lemmas 5.10-5.13 (existence of :math:`\\hat A, Q, \\hat C_2,
\\hat D`) are solved by least squares in :func:`abstract_subsystem` (Table 1, steps 3, 6-8).

**Explicit constants of the composed function** (ddma, [elementary]; theory register R-0046).
With linear :math:`\\eta_i(s) = c_i s`, quadratic :math:`\\rho_i(s) = r_i s^2` and
:math:`\\alpha_i(r) = a_i r^2`, the functions (4.6a)-(4.6b) of the proof are
:math:`\\eta(s) = (\\min_i c_i) s` and :math:`\\rho(s) = (\\max_i \\mu_i r_i) s^2`; the output
distance satisfies :math:`\\|y_1 - \\hat y_1\\|^2 = \\sum_i \\|y_{1i} - \\hat y_{1i}\\|^2 \\le
\\sum_i V_i/a_i \\le (\\max_i 1/(\\mu_i a_i)) V` (a sharper :math:`\\alpha` than the source's,
which bounds the norm by the sum of the norms). By the comparison lemma, along every joint run
through the interface with :math:`\\|\\hat u\\|_\\infty \\le \\nu`,
:math:`V(t) \\le e^{-ct}V(0) + (1 - e^{-ct})\\rho\\nu^2/c \\le \\max(V(0), \\rho\\nu^2/c)`, so

.. math::

   \\|y_1(t) - \\hat y_1(t)\\| \\le \\sqrt{\\max_i \\tfrac{1}{\\mu_i a_i}\\,
   \\max\\!\\big(V(0), \\tfrac{\\rho}{c}\\nu^2\\big)}

for all :math:`t \\ge 0` (the explicit form of Thm. 3.3 for these functions).

Not covered (source Sec. 5 with a slope-restricted nonlinearity :math:`E\\varphi(Fx)`,
Thm. 5.8 on preserving controllable behaviours, the distributed (ADMM) search of Remark 5.4,
discrete time). Rounding is not certified: all checks are in double precision with relative
tolerances (an uncertified assumption on every guarantee).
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
from ..core.system.timedomain import ContinuousTime
from ..numerics.certificates import TOL, CertificateError, sdp_available
from .approximate_bisimulation import LevelSetWitness, _common_output_space
from .hierarchical_control import LinearInterface

__all__ = [
    "ZA18",
    "LinearSubsystem",
    "StorageFunction",
    "NetworkSimulationFunction",
    "interconnect",
    "network",
    "abstract_subsystem",
    "storage_function",
    "abstract_coupling",
    "compose",
    "simulate",
]

ZA18 = "zamani2018compositional"
#: relative tolerance of the matrix equations (5.4), (5.8), (4.2)
EQ_TOL = 1e-9


def _m(X, rows=None, cols=None, name="matrix") -> np.ndarray:
    X = np.asarray(X, float)
    if X.ndim == 0:
        X = X.reshape(1, 1)
    elif X.ndim == 1:
        X = X.reshape(-1, 1) if cols == 1 else X.reshape(1, -1)
    if rows is not None and X.shape[0] != rows:
        raise ValueError(f"{name} must have {rows} rows, not {X.shape[0]}")
    if cols is not None and X.shape[1] != cols:
        raise ValueError(f"{name} must have {cols} columns, not {X.shape[1]}")
    return X


def _rel(res, *scale) -> float:
    s = max([np.linalg.norm(a) for a in scale] + [1e-300])
    return float(np.linalg.norm(res) / s)


def _psd_margin(S) -> tuple[float, float]:
    """(largest eigenvalue, scale) of the symmetric part of ``S``."""
    S = 0.5 * (S + S.T)
    if S.size == 0:
        return 0.0, 1.0
    return float(np.linalg.eigvalsh(S)[-1]), max(float(np.linalg.norm(S, 2)), 1e-300)


def _blkdiag(mats) -> np.ndarray:
    rows = sum(m.shape[0] for m in mats)
    cols = sum(m.shape[1] for m in mats)
    out = np.zeros((rows, cols))
    i = j = 0
    for m in mats:
        out[i : i + m.shape[0], j : j + m.shape[1]] = m
        i += m.shape[0]
        j += m.shape[1]
    return out


# ----------------------------------------------------------------------------- subsystems


@dataclass(frozen=True, eq=False)
class LinearSubsystem:
    """A continuous-time linear subsystem :math:`\\Sigma = (A, B, C_1, C_2, D)`
    (`zamani2018compositional` (5.1) with no nonlinearity, Remark 5.1):
    :math:`\\dot x = Ax + Bu + Dw`, external output :math:`y_1 = C_1 x`, internal output
    :math:`y_2 = C_2 x`, internal input :math:`w`."""

    A: np.ndarray
    B: np.ndarray
    C1: np.ndarray
    C2: np.ndarray
    D: np.ndarray
    name: str = ""

    def __post_init__(self):
        A = _m(self.A, name="A")
        n = A.shape[0]
        if A.shape != (n, n):
            raise ValueError("A must be square")
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "B", _m(self.B, n, None if np.ndim(self.B) > 1 else 1, "B"))
        object.__setattr__(self, "C1", _m(self.C1, None, n, "C1"))
        object.__setattr__(self, "C2", _m(self.C2, None, n, "C2"))
        object.__setattr__(self, "D", _m(self.D, n, None if np.ndim(self.D) > 1 else 1, "D"))

    @property
    def n(self) -> int:
        """State dimension."""
        return self.A.shape[0]

    @property
    def m(self) -> int:
        """External input dimension."""
        return self.B.shape[1]

    @property
    def p(self) -> int:
        """Internal input dimension."""
        return self.D.shape[1]

    @property
    def q1(self) -> int:
        """External output dimension."""
        return self.C1.shape[0]

    @property
    def q2(self) -> int:
        """Internal output dimension."""
        return self.C2.shape[0]

    def to_system(self, name: str = "") -> LinearSystem:
        """The subsystem as a core component of a :class:`~ddma.core.Network`: the
        continuous-time :class:`~ddma.core.LinearSystem` :math:`\\dot x = Ax + Bu + Dw`
        with the internal input :math:`w` on ddma's disturbance channel (:math:`E = D`) and
        output the internal output :math:`y_2 = C_2 x` (what the coupling reads), state,
        input and disturbance sets unconstrained. The external output :math:`y_1 = C_1 x`
        stays in :attr:`C1`."""
        free = lambda k: Box(np.full(k, -np.inf), np.full(k, np.inf))  # noqa: E731
        return LinearSystem(
            A=self.A, B=self.B, E=self.D, C=self.C2, state_space=free(self.n),
            input_space=free(self.m), disturbance=free(self.p), output_space=free(self.q2),
            time=ContinuousTime(), name=name or self.name,
        )  # fmt: skip


def interconnect(subsystems, coupling, *, name: str = "") -> LinearSystem:
    """The interconnected system :math:`\\mathcal I(\\Sigma_1, \\dots, \\Sigma_N)` of
    `zamani2018compositional` Def. 4.1 as a continuous-time :class:`~ddma.core.LinearSystem`:
    :math:`A = \\mathrm{diag}(A_i) + \\mathrm{diag}(D_i)\\, M\\, \\mathrm{diag}(C_{2i})`,
    :math:`B = \\mathrm{diag}(B_i)`, :math:`C = \\mathrm{diag}(C_{1i})` (substituting
    :math:`w = M y_2`), state, input and output sets unconstrained."""
    subs = list(subsystems)
    if not subs:
        raise ValueError("at least one subsystem is needed")
    Mc = _m(coupling, sum(s.p for s in subs), sum(s.q2 for s in subs), "coupling")
    A = _blkdiag([s.A for s in subs]) + _blkdiag([s.D for s in subs]) @ Mc @ _blkdiag(
        [s.C2 for s in subs]
    )
    B = _blkdiag([s.B for s in subs])
    C = _blkdiag([s.C1 for s in subs])
    n, m = B.shape
    return LinearSystem(
        A=A,
        B=B,
        C=C,
        state_space=Box(np.full(n, -np.inf), np.full(n, np.inf)),
        input_space=Box(np.full(m, -np.inf), np.full(m, np.inf)),
        time=ContinuousTime(),
        name=name,
    )


def network(subsystems, coupling, *, name: str = ""):
    """The interconnection of `zamani2018compositional` Def. 4.1 as a core
    :class:`~ddma.core.Network`: components :meth:`LinearSubsystem.to_system` (internal
    input on the disturbance channel, output :math:`y_2`), the external inputs passed
    through (:math:`u_i = u_{e,i}`) and :math:`w = M y_2` (a
    :class:`~ddma.core.LinearCoupling` that reads the component outputs). Its
    ``system.rhs`` is the vector field of :func:`interconnect`, which gives the same
    network in closed linear form (tested); the network's output is the stacked
    :math:`y_2`, the closed form's the stacked external outputs :math:`y_1`."""
    from ..core.network.interconnection import LinearCoupling
    from ..core.network.interconnection import interconnect as _core_interconnect

    subs = list(subsystems)
    if not subs:
        raise ValueError("at least one subsystem is needed")
    Mc = _m(coupling, sum(s.p for s in subs), sum(s.q2 for s in subs), "coupling")
    comps = [s.to_system(name=s.name or f"subsystem {i + 1}") for i, s in enumerate(subs)]
    return _core_interconnect(comps, disturbance_coupling=LinearCoupling(F_y=Mc), name=name)


def _lstsq_exact(lhs, rhs, what):
    sol, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
    if _rel(lhs @ sol - rhs, rhs) > 1e-8 and np.linalg.norm(rhs) > 0:
        raise ValueError(what)
    return sol


def abstract_subsystem(concrete: LinearSubsystem, P, H, Z, W_hat, B_hat=None, *, name=""):
    """An abstraction :math:`\\hat\\Sigma = (\\hat A, \\hat B, \\hat C_1, \\hat C_2, \\hat D)`
    for the injective map ``P`` (`zamani2018compositional` Table 1, steps 3, 6-8):
    :math:`\\hat A, Q` from :math:`AP = P\\hat A - BQ` (5.8a; exists iff
    :math:`\\operatorname{im} AP \\subseteq \\operatorname{im} P + \\operatorname{im} B`,
    Lemma 5.10), :math:`\\hat C_1 = C_1 P` (5.8b), :math:`\\hat C_2` with
    :math:`H\\hat C_2 = C_2 P` (which gives (5.8c)-(5.8d) for every :math:`X`; Lemma 5.11),
    :math:`\\hat D` with :math:`P\\hat D = Z\\hat W` (5.8g; Lemma 5.13), and :math:`\\hat B`
    as given (default :math:`I`, "the choice of :math:`\\hat B` is free"). Solved by least
    squares; raises if an equation has no exact solution. Returns ``(abstract, Q)``."""
    A, B, C1, C2 = concrete.A, concrete.B, concrete.C1, concrete.C2
    n = concrete.n
    P = _m(P, n, None, "P")
    r = P.shape[1]
    if np.linalg.matrix_rank(P) != r:
        raise ValueError("P must be injective")
    H = _m(H, C2.shape[0], None, "H")
    Z = _m(Z, n, None, "Z")
    W_hat = _m(W_hat, Z.shape[1], None, "W_hat")
    Pp = np.linalg.pinv(P)
    if _rel(A @ P - P @ Pp @ A @ P, A @ P) <= 1e-12:  # im AP in im P: Q = 0
        Ah, Q = Pp @ A @ P, np.zeros((concrete.m, r))
    else:
        sol = _lstsq_exact(
            np.hstack([P, -B]), A @ P, "im(AP) must lie in im(P) + im(B) (Lemma 5.10)"
        )
        Ah, Q = sol[:r], sol[r:]
    C2h = _lstsq_exact(H, C2 @ P, "no C2_hat with H C2_hat = C2 P (Lemma 5.11)")
    Dh = _lstsq_exact(P, Z @ W_hat, "im(Z W_hat) must lie in im(P) (Lemma 5.13)")
    Bh = np.eye(r) if B_hat is None else _m(B_hat, r, None, "B_hat")
    return LinearSubsystem(Ah, Bh, C1 @ P, C2h, Dh, name=name), Q


# ----------------------------------------------------------------------------- storage function


@dataclass(frozen=True, eq=False)
class StorageFunction:
    """A checked quadratic storage function :math:`V(x, \\hat x) = (x - P\\hat x)^\\top
    \\widehat M (x - P\\hat x)` from ``abstract`` to ``concrete`` with its interface
    (`zamani2018compositional` Def. 3.1, (5.3), (5.10), Thm. 5.5; :func:`storage_function`).

    ``X`` is the full symmetric supply matrix :math:`[[X^{11}, X^{12}], [X^{21}, X^{22}]]`;
    ``W``, ``W_hat``, ``H`` the matrices of (3.2); ``interface`` the
    :class:`~ddma.methods.hierarchical_control.LinearInterface` :math:`u = \\tilde R\\hat u +
    Q\\hat x + K(x - P\\hat x)`; ``rate`` :math:`c` and ``input_coeff`` :math:`r` with
    :math:`\\eta(s) = cs`, :math:`\\rho(s) = rs^2`; ``alpha_coeff`` :math:`a` with
    :math:`\\alpha(r) = ar^2`; ``residuals`` the relative residuals of the matrix equations;
    ``margin`` the largest eigenvalue of the linear part of (5.5) (relative to its scale,
    at most :data:`ddma.numerics.certificates.TOL`)."""

    concrete: LinearSubsystem
    abstract: LinearSubsystem
    Mhat: np.ndarray
    kappa: float
    X: np.ndarray
    W: np.ndarray
    W_hat: np.ndarray
    H: np.ndarray
    Z: np.ndarray
    interface: LinearInterface
    rate: float
    input_coeff: float
    alpha_coeff: float
    residuals: dict
    margin: float
    pi: float | None = None

    @property
    def P(self) -> np.ndarray:
        """The map :math:`P`."""
        return self.interface.P

    def value(self, x, x_hat) -> float:
        """:math:`V(x, \\hat x)`."""
        e = np.ravel(x) - self.P @ np.ravel(x_hat)
        return float(e @ self.Mhat @ e)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "storage_function",
            "form": "quadratic",
            "Mhat": self.Mhat.tolist(),
            "kappa": float(self.kappa),
            "X": self.X.tolist(),
            "W": self.W.tolist(),
            "W_hat": self.W_hat.tolist(),
            "H": self.H.tolist(),
            "interface": self.interface.to_dict(),
            "rate": float(self.rate),
            "input_coeff": float(self.input_coeff),
            "alpha_coeff": float(self.alpha_coeff),
        }


def _sqrtm_psd(M):
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    return (V * np.sqrt(np.maximum(w, 0.0))) @ V.T


def storage_function(
    concrete: LinearSubsystem,
    abstract: LinearSubsystem,
    P,
    *,
    Mhat,
    K,
    kappa: float,
    Z,
    W,
    W_hat,
    H,
    X11,
    X12,
    X22,
    Q=None,
    R=None,
    pi: float | None = None,
) -> StorageFunction:
    """Check that :math:`V = (x - P\\hat x)^\\top \\widehat M (x - P\\hat x)` is a storage
    function from ``abstract`` to ``concrete`` (`zamani2018compositional` Thm. 5.5 with
    :math:`E = 0`): Assumption 1 ((5.4) and the linear part of (5.5), see the module),
    :math:`\\widehat M \\succ 0`, :math:`X^{22} \\preceq 0`, :math:`\\hat\\kappa > 0`, and
    (5.8a)-(5.8d), (5.8g). :math:`X^{21} = (X^{12})^\\top`. ``Q`` defaults to 0, ``R`` to the
    minimiser (5.15). ``pi`` (:math:`0 < \\pi < \\hat\\kappa`, default :math:`\\hat\\kappa/2`)
    splits the decay between :math:`\\eta` and :math:`\\rho` when
    :math:`B\\tilde R \\ne P\\hat B`; otherwise it is not used (:math:`\\eta(s) =
    \\hat\\kappa s`, :math:`\\rho = 0` [elementary]). Equations to relative tolerance 1e-9,
    inequalities by eigenvalues to :data:`ddma.numerics.certificates.TOL`. Raises
    :class:`~ddma.numerics.certificates.CertificateError` when a condition fails."""
    c, a = concrete, abstract
    n, m, r = c.n, c.m, a.n
    P = _m(P, n, r, "P")
    Mh = _m(Mhat, n, n, "Mhat")
    Mh = 0.5 * (Mh + Mh.T)
    K = _m(K, m, n, "K")
    Q = np.zeros((m, r)) if Q is None else _m(Q, m, r, "Q")
    Z = _m(Z, n, None, "Z")
    W = _m(W, Z.shape[1], c.p, "W")
    W_hat = _m(W_hat, Z.shape[1], a.p, "W_hat")
    H = _m(H, c.q2, a.q2, "H")
    X11 = _m(X11, W.shape[0], W.shape[0], "X11")
    X12 = _m(X12, W.shape[0], c.q2, "X12")
    X22 = _m(X22, c.q2, c.q2, "X22")
    kappa = float(kappa)
    if not kappa > 0:
        raise CertificateError("kappa_hat must be positive (Assumption 1)")
    if c.q1 != a.q1:
        raise ValueError("the external outputs must have the same dimension (Thm. 5.5)")
    if np.linalg.eigvalsh(Mh)[0] <= TOL * max(1.0, np.linalg.norm(Mh, 2)):
        raise CertificateError("Mhat must be positive definite (5.3)")
    l22, s22 = _psd_margin(X22)
    if l22 > TOL * s22:
        raise CertificateError("X22 must be negative semidefinite (Def. 3.1)")
    A, B, C1, C2, D = c.A, c.B, c.C1, c.C2, c.D
    res = {
        "(5.4)": _rel(D - Z @ W, D, Z @ W),
        "(5.8a)": _rel(A @ P - P @ a.A + B @ Q, A @ P, P @ a.A, B @ Q),
        "(5.8b)": _rel(C1 @ P - a.C1, C1 @ P, a.C1),
        "(5.8c)": _rel(X12 @ C2 @ P - X12 @ H @ a.C2, X12 @ C2 @ P, X12 @ H @ a.C2),
        "(5.8d)": _rel(X22 @ C2 @ P - X22 @ H @ a.C2, X22 @ C2 @ P, X22 @ H @ a.C2),
        "(5.8g)": _rel(P @ a.D - Z @ W_hat, P @ a.D, Z @ W_hat),
    }
    bad = {k: v for k, v in res.items() if v > EQ_TOL}
    if bad:
        raise CertificateError(f"matrix equations fail (relative residuals): {bad}")
    Acl = A + B @ K
    top = Acl.T @ Mh + Mh @ Acl + kappa * Mh - C2.T @ X22 @ C2
    off = Mh @ Z - C2.T @ X12.T
    S = np.block([[top, off], [off.T, -X11]])
    lmax, scale = _psd_margin(S)
    if lmax > TOL * scale:
        raise CertificateError(
            f"the linear part of (5.5) fails: largest eigenvalue {lmax:.3g} (scale {scale:.3g})"
        )
    if R is None:
        if np.linalg.matrix_rank(B) < B.shape[1]:
            raise CertificateError("(5.15) needs B with full column rank; give R explicitly")
        R = np.linalg.solve(B.T @ Mh @ B, B.T @ Mh @ P @ a.B)  # (5.15)
    R = _m(R, m, a.m, "R")
    gap = float(np.linalg.norm(_sqrtm_psd(Mh) @ (B @ R - P @ a.B), 2))
    gap_scale = max(np.linalg.norm(B @ R), np.linalg.norm(P @ a.B), 1e-300)
    if gap <= EQ_TOL * gap_scale * np.sqrt(np.linalg.norm(Mh, 2)):
        rate, coeff, pi_used = kappa, 0.0, None
    else:
        pi_used = 0.5 * kappa if pi is None else float(pi)
        if not 0 < pi_used < kappa:
            raise ValueError("pi must lie in (0, kappa_hat) (proof of Thm. 5.5)")
        rate, coeff = kappa - pi_used, gap**2 / pi_used
    CtC = C1.T @ C1
    lmax_c = float(np.linalg.eigvalsh(0.5 * (CtC + CtC.T))[-1])
    if lmax_c <= 0:
        raise ValueError("C1 must be nonzero (alpha in the proof of Thm. 5.5)")
    alpha = float(np.linalg.eigvalsh(Mh)[0]) / lmax_c
    X = np.block([[X11, X12], [X12.T, X22]])
    itf = LinearInterface(R, Q, K, P)
    return StorageFunction(
        c, a, Mh, kappa, X, W, W_hat, H, Z, itf, rate, coeff, alpha, res, lmax / scale, pi_used
    )


# ----------------------------------------------------------------------------- composition


def _structure(pairs):
    W = _blkdiag([f.W for f in pairs])
    Wh = _blkdiag([f.W_hat for f in pairs])
    H = _blkdiag([f.H for f in pairs])
    return W, Wh, H


def _X_mu(pairs, mu):
    """:math:`X(\\mu_1 X_1, \\dots, \\mu_N X_N)` of (4.4)."""
    k1 = [f.W.shape[0] for f in pairs]
    X11 = _blkdiag([m * f.X[:k, :k] for m, f, k in zip(mu, pairs, k1)])
    X12 = _blkdiag([m * f.X[:k, k:] for m, f, k in zip(mu, pairs, k1)])
    X22 = _blkdiag([m * f.X[k:, k:] for m, f, k in zip(mu, pairs, k1)])
    return np.block([[X11, X12], [X12.T, X22]])


def abstract_coupling(pairs, coupling) -> np.ndarray:
    """The abstract coupling :math:`\\widehat{\\mathcal M}` with :math:`WMH =
    \\hat W\\widehat{\\mathcal M}` (`zamani2018compositional` (4.2)), by least squares;
    raises if no exact solution exists. (For the aggregation of a graph Laplacian this is the
    equitable-partition condition of the source's (6.3).)"""
    pairs = list(pairs)
    W, Wh, H = _structure(pairs)
    Mc = _m(coupling, W.shape[1], H.shape[0], "coupling")
    return _lstsq_exact(Wh, W @ Mc @ H, "no abstract coupling solves W M H = W_hat M_hat (4.2)")


def _lmi_matrix(pairs, Mc, mu):
    """The left-hand side of (4.1), :math:`[WM; I]^\\top X(\\mu_1 X_1, \\dots) [WM; I]`."""
    W, _, _ = _structure(pairs)
    T = np.vstack([W @ Mc, np.eye(Mc.shape[1])])
    return T.T @ _X_mu(pairs, mu) @ T


def _lmi_blocks(pairs, Mc):
    """The matrices :math:`G_i` with (4.1) = :math:`\\sum_i \\mu_i G_i \\preceq 0`."""
    out = []
    for i in range(len(pairs)):
        e = np.zeros(len(pairs))
        e[i] = 1.0
        out.append(_lmi_matrix(pairs, Mc, e))
    return out


def _find_mu(G):
    """:math:`\\mu \\ge 1` (componentwise) with :math:`\\sum_i \\mu_i G_i \\preceq 0` and the
    smallest :math:`\\sum_i \\mu_i`, by SDP (CVXPY); None if infeasible."""
    import cvxpy as cp

    mu = cp.Variable(len(G))
    S = sum(mu[i] * G[i] for i in range(len(G)))
    S = 0.5 * (S + S.T)
    prob = cp.Problem(cp.Minimize(cp.sum(mu)), [S << 0, mu >= 1])
    for s in [s for s in ("CLARABEL", "SCS") if s in cp.installed_solvers()]:
        try:
            prob.solve(solver=s)
        except Exception:  # solver failure: try the next one
            continue
        if prob.status in ("optimal", "optimal_inaccurate") and mu.value is not None:
            return np.maximum(np.asarray(mu.value, float), 1.0)
    return None


@dataclass(frozen=True, eq=False)
class NetworkSimulationFunction:
    """:math:`V = \\sum_i \\mu_i V_i`, a simulation function from the network of abstractions
    (coupling ``coupling_hat``) to the concrete network (coupling ``coupling``)
    (`zamani2018compositional` Thm. 4.2; :func:`compose`).

    ``concrete``, ``abstract``: the interconnected :class:`~ddma.core.LinearSystem` records;
    ``interface``: the block-diagonal :class:`~ddma.methods.hierarchical_control.LinearInterface`;
    ``rate`` :math:`c = \\min_i c_i`, ``input_coeff`` :math:`\\rho = \\max_i \\mu_i r_i`,
    ``output_coeff`` :math:`\\max_i 1/(\\mu_i a_i)` (module docstring, [elementary]);
    ``margin``: largest eigenvalue of (4.1) relative to its scale; ``residual``: relative
    residual of (4.2)."""

    pairs: tuple
    mu: np.ndarray
    coupling: np.ndarray
    coupling_hat: np.ndarray
    concrete: Any
    abstract: Any
    interface: LinearInterface
    rate: float
    input_coeff: float
    output_coeff: float
    margin: float
    residual: float
    how: str = field(default="given")

    def value(self, x, x_hat) -> float:
        """:math:`V(x, \\hat x) = \\sum_i \\mu_i V_i(x_i, \\hat x_i)`."""
        x, x_hat = np.ravel(x), np.ravel(x_hat)
        out, i, j = 0.0, 0, 0
        for mu, f in zip(self.mu, self.pairs):
            out += mu * f.value(x[i : i + f.concrete.n], x_hat[j : j + f.abstract.n])
            i += f.concrete.n
            j += f.abstract.n
        return float(out)

    def decrease(self) -> Decrease:
        """The inequality :math:`\\dot V \\le -c V + \\rho\\nu^2` as the record shared by all
        certificate functions (:class:`ddma.core.Decrease`, R-0295); its largest value is
        :meth:`level`."""
        coeff = self.input_coeff
        return Decrease(self.rate, gain=lambda nu: coeff * nu**2, time="continuous")

    def level(self, nu: float, v0: float = 0.0) -> float:
        """:math:`\\max(V_0, \\rho\\nu^2/c)`: :math:`V` stays below it along every joint run
        with :math:`V(0) \\le V_0` and :math:`\\|\\hat u\\|_\\infty \\le \\nu` [elementary]."""
        return float(max(v0, self.input_coeff * float(nu) ** 2 / self.rate))

    def output_bound(self, nu: float, v0: float = 0.0, t: float | None = None) -> float:
        """Bound on :math:`\\|y_1(t) - \\hat y_1(t)\\|` along the joint runs with
        :math:`V(0) \\le` ``v0`` and :math:`\\|\\hat u\\|_\\infty \\le` ``nu``: for all
        :math:`t` (``t=None``), or at time ``t`` with the decaying form
        :math:`e^{-ct}V_0 + (1 - e^{-ct})\\rho\\nu^2/c` (module docstring, [elementary])."""
        if t is None:
            v = self.level(nu, v0)
        else:
            d = np.exp(-self.rate * float(t))
            v = d * v0 + (1 - d) * self.input_coeff * float(nu) ** 2 / self.rate
        return float(np.sqrt(self.output_coeff * v))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "simulation_function",
            "form": "sum of quadratic storage functions",
            "mu": self.mu.tolist(),
            "pairs": [f.to_dict() for f in self.pairs],
            "coupling_hat": self.coupling_hat.tolist(),
            "rate": float(self.rate),
            "input_coeff": float(self.input_coeff),
            "output_coeff": float(self.output_coeff),
        }

    def as_abstraction(self, nu: float, v0: float = 0.0) -> Abstraction:
        """The :class:`ddma.core.Abstraction` for abstract inputs with
        :math:`\\|\\hat u\\|_\\infty \\le` ``nu`` and initial pairs with :math:`V \\le` ``v0``:
        relation kind ``simulation_function`` (abstract network on the left, block-diagonal
        interface, Euclidean distance of the external outputs, precision
        :meth:`output_bound`, witness the level set :math:`\\{V \\le` :meth:`level` :math:`\\}`),
        published with ddma's explicit constants (`zamani2018compositional` Thm. 3.3, 4.2,
        5.5; R-0046)."""
        eps = self.output_bound(nu, v0)
        relation = Relation(
            "simulation_function",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(eps),
            witness=LevelSetWitness(self, self.level(nu, v0)),
            interface=self.interface,
        )
        worst = max(max(f.residuals.values()) for f in self.pairs)
        assumptions = (
            Assumption(
                "storage_functions",
                f"each of the {len(self.pairs)} pairs meets Assumption 1 and (5.8) (Thm. 5.5, "
                f"E = 0; largest relative residual {worst:.1e}, eigenvalue checks to "
                f"relative {TOL:g})",
            ),
            Assumption(
                "composition",
                f"(4.1) with mu = {np.round(self.mu, 6).tolist()} (largest relative "
                f"eigenvalue {self.margin:.2e}) and (4.2) (relative residual "
                f"{self.residual:.1e})",
                parameters={"how": self.how},
            ),
            Assumption(
                "abstract_input",
                f"the abstract controller keeps ||u_hat(t)|| <= nu = {nu:g} at all times",
                parameters={"nu": float(nu)},
                certified=False,
            ),
            Assumption(
                "rounding",
                "floating-point rounding in the equation and eigenvalue checks is not certified",
                certified=False,
            ),
        )
        src = Citation(ZA18, "Def. 3.1, Def. 3.2, Thm. 3.3, Thm. 4.2, Thm. 5.5, (5.15)")
        g_rel = Guarantee(
            RelationHolds(relation),
            assumptions=assumptions,
            sources=(src,),
            results=("R-0046",),
            note="sum of quadratic storage functions of linear subsystems composed by the "
            "dissipativity condition (4.1)-(4.2) (Zamani-Arcak 2018); mu_i > 0",
        )
        g_err = Guarantee(
            ErrorBound(
                metric="||y1_hat(t) - y1(t)||_2 for all t along the joint runs through the "
                "interface",
                value=eps,
            ),
            depends_on=(g_rel,),
            sources=(Citation(ZA18, "Thm. 3.3"),),
            results=("R-0046",),
        )
        method = Method(
            "ddma.compositional",
            sources=(src,),
            parameters={
                "mu": self.mu.tolist(),
                "rate": self.rate,
                "input_coeff": self.input_coeff,
                "output_coeff": self.output_coeff,
                "nu": float(nu),
                "v0": float(v0),
                "how": self.how,
            },
        )
        s_a, s_c = _common_output_space(self.abstract, self.concrete)
        return Abstraction(s_c, s_a, relation, (g_rel, g_err), method)


def compose(pairs, coupling, *, mu=None, coupling_hat=None, search: str = "auto"):
    """Compose storage functions into a network simulation function
    (`zamani2018compositional` Thm. 4.2).

    ``pairs``: the :class:`StorageFunction` of each subsystem, in network order;
    ``coupling``: the concrete coupling matrix :math:`M`; ``coupling_hat``: the abstract one
    (default: solved from (4.2), :func:`abstract_coupling`). ``mu``: the weights (all
    :math:`> 0`); default all ones, and when (4.1) fails with them and ``search`` is
    ``"auto"`` or ``"sdp"`` an SDP looks for :math:`\\mu \\ge 1` (CVXPY). (4.1) is checked by
    eigenvalues (relative tolerance :data:`ddma.numerics.certificates.TOL`), (4.2) to relative 1e-9.
    Raises :class:`~ddma.numerics.certificates.CertificateError` when no weights pass."""
    pairs = tuple(pairs)
    if not pairs:
        raise ValueError("at least one storage function is needed")
    W, Wh, H = _structure(pairs)
    Mc = _m(coupling, W.shape[1], H.shape[0], "coupling")
    Mh = (
        abstract_coupling(pairs, Mc)
        if coupling_hat is None
        else _m(coupling_hat, Wh.shape[1], H.shape[1], "coupling_hat")
    )
    resid = _rel(W @ Mc @ H - Wh @ Mh, W @ Mc @ H, Wh @ Mh)
    if resid > EQ_TOL:
        raise CertificateError(f"(4.2) fails: relative residual {resid:.2e}")

    def margin(m):
        lmax, scale = _psd_margin(_lmi_matrix(pairs, Mc, m))
        return lmax / scale

    how = "given"
    if mu is None:
        mu = np.ones(len(pairs))
        how = "ones"
        if margin(mu) > TOL and search in ("auto", "sdp"):
            if not sdp_available():
                raise CertificateError(
                    "(4.1) fails with mu = 1 and no SDP solver is installed (pip install ddma[sdp])"
                )
            found = _find_mu(_lmi_blocks(pairs, Mc))
            if found is not None:
                mu, how = found, "sdp"
    mu = np.asarray(mu, float).ravel()
    if mu.size != len(pairs):
        raise ValueError(f"mu needs {len(pairs)} entries")
    if np.any(~(mu > 0)) or np.any(~np.isfinite(mu)):
        raise ValueError("every mu_i must be positive and finite (Thm. 4.2; see the module)")
    mg = margin(mu)
    if mg > TOL:
        raise CertificateError(f"(4.1) fails: largest relative eigenvalue {mg:.3g}")
    concrete = interconnect([f.concrete for f in pairs], Mc, name="concrete network")
    abstract = interconnect([f.abstract for f in pairs], Mh, name="abstract network")
    itf = LinearInterface(
        _blkdiag([f.interface.R for f in pairs]),
        _blkdiag([f.interface.Q for f in pairs]),
        _blkdiag([f.interface.K for f in pairs]),
        _blkdiag([f.interface.P for f in pairs]),
    )
    rate = min(f.rate for f in pairs)
    coeff = max(m * f.input_coeff for m, f in zip(mu, pairs))
    out = max(1.0 / (m * f.alpha_coeff) for m, f in zip(mu, pairs))
    return NetworkSimulationFunction(
        pairs, mu, Mc, Mh, concrete, abstract, itf, rate, coeff, out, mg, resid, how
    )


def simulate(net: NetworkSimulationFunction, x0, x_hat0, u_hat, t_end: float, *, n_eval=2001):
    """Joint run of the abstract network and of the concrete network through the interface,
    with the abstract input ``u_hat(t, x_hat)`` (callable returning an array). Integrated with
    :func:`scipy.integrate.solve_ivp` (RK45, rtol 1e-10, atol 1e-12; numerical, for
    illustration and tests). Returns a dict with ``t``, ``x``, ``x_hat``, ``u``, ``u_hat``,
    ``y``, ``y_hat``, ``V``."""
    from scipy.integrate import solve_ivp

    if not float(t_end) > 0:
        raise ValueError("t_end must be positive")
    c, a, itf = net.concrete, net.abstract, net.interface
    n = c.A.shape[0]

    def rhs(t, s):
        x, xh = s[:n], s[n:]
        v = np.atleast_1d(u_hat(t, xh))
        u = itf.concrete_inputs(x, xh, v)
        return np.concatenate([c.A @ x + c.B @ u, a.A @ xh + a.B @ v])

    T = np.linspace(0.0, float(t_end), int(n_eval))
    sol = solve_ivp(
        rhs,
        (0.0, float(t_end)),
        np.concatenate([np.ravel(x0), np.ravel(x_hat0)]).astype(float),
        t_eval=T,
        rtol=1e-10,
        atol=1e-12,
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
        "y": X @ c.C.T,
        "y_hat": Xh @ a.C.T,
        "V": np.array([net.value(x, xh) for x, xh in zip(X, Xh)]),
    }
