"""Hierarchical control of a linear system through a monotone model of twice the size.

Implements [makdesi_hierarchical], Secs. II to V-A. The concrete system is
:math:`x^+ = A x + B u + E w + c` (the source writes D for E and has c = 0) with inputs in a box U
and disturbances in a box W.

- :func:`embed` builds the abstract system (13): the state :math:`\\hat x = (\\hat x_1, \\hat x_2)`
  stands for the interval :math:`[-\\hat x_2, \\hat x_1]`, all matrices are entrywise
  non-negative, and the disturbance is the constant :math:`\\hat w = (\\overline w,
  -\\underline w)`.
- :func:`track` checks the simulation function :math:`V(x, \\hat x) = \\|x - P \\hat x\\|_M` of
  Theorem 1 and Corollary 1 and returns the tracking radius (5) and the margins (18), (20).
- :class:`HierarchicalModel` holds both, the tightened sets of Prop. 2 and eq. (21), and the
  :class:`~ddma.core.Abstraction` record.

A monotone barrier on the abstract system is found and checked in
:mod:`ddma.methods.monotone_barrier`. The method page is :doc:`/methods/makdesi_hierarchical`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import (
    Abstraction,
    Assumption,
    Box,
    Citation,
    ErrorBound,
    Guarantee,
    LinearSystem,
    Method,
    RelationHolds,
    is_discrete_time,
)
from ..core.certificate.decrease import Decrease
from ..core.relation.relations import Distance, Precision, Relation
from ..core.system.statespace import _FeedthroughOutput, _LinearOutput, identity_output
from .approximate_bisimulation import LevelSetWitness, _common_output_space
from .hierarchical_control import LinearInterface

__all__ = ["HierarchicalModel", "Tracking", "embed", "lift", "track"]

SOURCE = "makdesi_hierarchical"
#: relative tolerance of the eigenvalue checks of (6) and (7)
TOL = 1e-9


def lift(x) -> np.ndarray:
    """The abstract state :math:`(x, -x)` of the interval that holds only ``x`` (rows)."""
    x = np.asarray(x, float)
    return np.concatenate([x, -x], axis=-1)


def _lifted(M) -> np.ndarray:
    pos, neg = np.maximum(M, 0.0), np.maximum(-M, 0.0)
    return np.block([[pos, neg], [neg, pos]])


def _half(n: int) -> np.ndarray:
    return 0.5 * np.hstack([np.eye(n), -np.eye(n)])


def _bounded_box(S, name: str) -> Box:
    if not isinstance(S, Box) or not (np.all(np.isfinite(S.lo)) and np.all(np.isfinite(S.hi))):
        raise ValueError(f"{name} must be a bounded box")
    return S


def linear_output(system) -> bool:
    """Whether the outputs of a :class:`~ddma.core.system.statespace.LinearSystem` are those of its
    matrices C and D."""
    own = system.output_map
    return (
        own is None
        or own is identity_output
        or isinstance(own, (_LinearOutput, _FeedthroughOutput))
    )


def _check_concrete(system) -> None:
    if not isinstance(system, LinearSystem) or not is_discrete_time(system):
        raise ValueError("needs a linear system in discrete time")
    if np.any(system.D):
        raise ValueError("the output must not depend on the input")
    if not linear_output(system):
        raise ValueError("the output must be C x, not a map of its own")
    if system.measurement_noise is not None:
        raise ValueError("the interface needs the exact state, without measurement noise")
    if system.n_w:
        _disturbance_box(system)


def _disturbance_box(system) -> Box:
    given = system.disturbance
    return _bounded_box(None if given is None else given.support, "the disturbance set")


def embed(system: LinearSystem) -> LinearSystem:
    """The monotone abstract system (13) of a linear system, with output :math:`\\hat C = CP`.

    Its disturbance set is the single point :math:`\\hat w = (\\overline w, -\\underline w)`."""
    _check_concrete(system)
    n_w = system.n_w
    point = None
    if n_w:
        W = _disturbance_box(system)
        w = np.concatenate([W.hi, -W.lo])
        point = Box(w, w)
    n, m = system.n_x, system.n_u
    return LinearSystem(
        _lifted(system.A),
        _lifted(system.B),
        state_space=Box(np.full(2 * n, -np.inf), np.full(2 * n, np.inf)),
        input_space=Box(np.full(2 * m, -np.inf), np.full(2 * m, np.inf)),
        E=_lifted(system.E) if n_w else None,
        disturbance=point,
        c=lift(system.c),
        C=system.C @ _half(n),
        name="monotone embedding" + (f" of {system.name}" if system.name else ""),
    )


@dataclass(frozen=True, eq=False)
class Tracking:
    """A checked simulation function :math:`V = \\|x - P\\hat x\\|_M` (Thm. 1 of the source).

    ``rate``: the contraction :math:`\\alpha`; ``disturbance_gain``: :math:`\\gamma_w
    (\\Delta_\\omega)`; ``radius``: :math:`\\bar\\gamma_w` (5), a level that V never leaves;
    ``state_margin``: :math:`\\delta` (20); ``input_margin``: :math:`\\eta` (18);
    ``checks``: the smallest eigenvalues behind (6) and (7), both non-negative up to rounding."""

    system: LinearSystem
    M: np.ndarray
    K: np.ndarray
    Q_lyap: np.ndarray
    rate: float
    disturbance_gain: float
    radius: float
    state_margin: np.ndarray
    input_margin: np.ndarray
    checks: tuple

    def distance(self, x, z) -> np.ndarray:
        """:math:`\\|x - z\\|_M` for rows of concrete states and interval midpoints."""
        e = np.asarray(x, float) - np.asarray(z, float)
        return np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", e, self.M, e), 0.0))

    def value(self, x_c, x_a) -> float:
        """:math:`V(x, \\hat x)` at one pair."""
        x_a = np.asarray(x_a, float)
        return float(self.distance(x_c, _half(len(x_a) // 2) @ x_a))

    def size(self, r: float) -> float:
        """The largest :math:`\\|e\\|_M` with every :math:`|e_i| \\le r`, or a little more."""
        return float(r * np.sqrt(np.abs(self.M).sum()))

    def decrease(self) -> Decrease:
        """:math:`V^+ \\le (1 - \\alpha) V + \\gamma_w` as a :class:`~ddma.core.Decrease`."""
        return Decrease(1.0 - self.rate, self.disturbance_gain)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "simulation_function",
            "form": "||x - P x_hat||_M",
            "M": self.M.tolist(),
            "K": self.K.tolist(),
            "rate": self.rate,
            "radius": self.radius,
        }


def _lyapunov(A, Q) -> np.ndarray:
    """The solution of :math:`A^T M A - M = -Q` (a linear system in the entries of M)."""
    n = len(A)
    M = np.linalg.solve(np.eye(n * n) - np.kron(A.T, A.T), Q.reshape(-1)).reshape(n, n)
    return 0.5 * (M + M.T)


def track(system: LinearSystem, K, Q_lyap, *, M=None) -> Tracking:
    """The simulation function of Theorem 1 and Corollary 1 for the feedback gain ``K``.

    ``M`` defaults to the solution of :math:`A_K^T M A_K - M = -(Q_{lyap} + C^T C)` (proof of
    Lemma 1); a given M is checked. The rate is :math:`\\alpha = \\lambda_{min}(Q_{lyap}) /
    (2 \\lambda_{max}(M))` (12)."""
    _check_concrete(system)
    A, B, C, E = (np.asarray(X, float) for X in (system.A, system.B, system.C, system.E))
    n, m = system.n_x, system.n_u
    K = np.array(K, float).reshape(m, n)
    Q = np.array(Q_lyap, float).reshape(n, n)
    if not np.allclose(Q, Q.T) or np.linalg.eigvalsh(Q)[0] <= 0:
        raise ValueError("Q_lyap must be symmetric positive definite")
    A_K = A + B @ K
    if np.max(np.abs(np.linalg.eigvals(A_K))) >= 1:
        raise ValueError("A + B K must be Schur stable")
    M = _lyapunov(A_K, Q + C.T @ C) if M is None else np.array(M, float).reshape(n, n)
    if not np.allclose(M, M.T, rtol=1e-12, atol=0) or np.linalg.eigvalsh(M)[0] <= 0:
        raise ValueError("M must be symmetric positive definite")
    checks = (
        float(np.linalg.eigvalsh(M - C.T @ C)[0]),
        float(np.linalg.eigvalsh(M - A_K.T @ M @ A_K - Q)[0]),
    )
    top = float(np.linalg.eigvalsh(M)[-1])
    if min(checks) < -TOL * top:
        raise ValueError(f"M misses (6) or (7): smallest eigenvalues {checks}")
    alpha = float(np.linalg.eigvalsh(Q)[0]) / (2 * top)
    gain = 0.0
    if system.n_w:
        W = _disturbance_box(system)
        half = 0.5 * float(np.linalg.norm(W.hi - W.lo))
        gain = float(np.sqrt(max(np.linalg.eigvalsh(E.T @ M @ E)[-1], 0.0))) * half
    radius = gain / alpha
    inv = np.linalg.inv(M)
    for part in (K, Q, M):
        part.setflags(write=False)
    return Tracking(
        system,
        M,
        K,
        Q,
        alpha,
        gain,
        radius,
        radius * np.sqrt(np.diag(inv)),
        radius * np.sqrt(np.maximum(np.diag(K @ inv @ K.T), 0.0)),
        checks,
    )


@dataclass(frozen=True, eq=False)
class HierarchicalModel:
    """A linear system, its monotone embedding and the tracking bound between them.

    ``safe`` is the box C that the concrete state must not leave. The tightened sets of the
    source are ``tight_safe`` (:math:`\\mathcal C_\\gamma`), ``tight_inputs``
    (:math:`\\mathcal U_\\eta`) and ``corner`` (:math:`\\hat c_\\gamma` of (21))."""

    concrete: LinearSystem
    safe: Box
    tracking: Tracking
    abstract: LinearSystem = field(init=False)

    def __post_init__(self):
        _bounded_box(self.safe, "the safe set")
        U = _bounded_box(self.concrete.input_space, "the input set")
        if len(self.safe.lo) != self.concrete.n_x:
            raise ValueError("the safe set must have the dimension of the state")
        t = self.tracking
        if t.system is not self.concrete:
            raise ValueError("the tracking bound belongs to another system")
        if np.any(2 * t.state_margin >= self.safe.hi - self.safe.lo):
            raise ValueError(f"nothing is left of the safe set: state margin {t.state_margin}")
        if np.any(2 * t.input_margin > U.hi - U.lo):
            raise ValueError(f"nothing is left of the input set: input margin {t.input_margin}")
        object.__setattr__(self, "abstract", embed(self.concrete))

    @property
    def tight_safe(self) -> Box:
        """:math:`\\mathcal C_\\gamma = [\\underline c + \\delta, \\overline c - \\delta]`."""
        d = self.tracking.state_margin
        return Box(self.safe.lo + d, self.safe.hi - d)

    @property
    def tight_inputs(self) -> Box:
        """:math:`\\mathcal U_\\eta = [\\underline u + \\eta, \\overline u - \\eta]`."""
        d, U = self.tracking.input_margin, self.concrete.input_space
        return Box(U.lo + d, U.hi - d)

    @property
    def corner(self) -> np.ndarray:
        """:math:`\\hat c_\\gamma` of (21): the intervals inside ``tight_safe`` are the
        nonempty ones with :math:`\\hat x \\le \\hat c_\\gamma`."""
        C = self.tight_safe
        return np.concatenate([C.hi, -C.lo])

    @property
    def interface(self) -> LinearInterface:
        """The interface (17), :math:`u = R \\hat u + K (x - P \\hat x)`."""
        n, m = self.concrete.n_x, self.concrete.n_u
        return LinearInterface(_half(m), np.zeros((m, 2 * n)), self.tracking.K, _half(n))

    def step(self, x_hat, u_hat) -> np.ndarray:
        """:math:`\\hat f(\\hat x, \\hat u)` of (22) for rows."""
        s = self.abstract
        out = np.asarray(x_hat, float) @ s.A.T + np.asarray(u_hat, float) @ s.B.T + s.c
        return out + s.E @ s.disturbance.support.hi if s.n_w else out

    def as_abstraction(self) -> Abstraction:
        """The record: relation ``simulation_function`` (abstract system on the left), precision
        :math:`\\bar\\gamma_w`, witness :math:`\\{V \\le \\bar\\gamma_w\\}`."""
        t = self.tracking
        relation = Relation(
            "simulation_function",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(t.radius),
            witness=LevelSetWitness(t, t.radius),
            interface=self.interface,
        )
        assumptions = (
            Assumption(
                "certificate",
                "M >= C^T C (6) and A_K^T M A_K - M <= -Q_lyap (7), checked by eigenvalues "
                f"(relative tolerance {TOL:g})",
                parameters={"rate": t.rate},
            ),
            Assumption(
                "abstract_input",
                "the abstract input is a nonempty interval inside U_eta, so that the interface "
                "stays in U",
                certified=False,
            ),
            Assumption(
                "rounding", "floating-point rounding of M is not certified", certified=False
            ),
        )
        source = Citation(SOURCE, "Def. 1, Prop. 1, Thm. 1, Cor. 1")
        holds = Guarantee(
            RelationHolds(relation),
            assumptions=assumptions,
            sources=(source,),
            status="published",
            note="a constant c, which the source does not have, moves both midpoint and state by c "
            "and leaves their distance as it is; the radius covers the unmeasured disturbance and "
            "does not depend on the abstract input",
        )
        error = Guarantee(
            ErrorBound(
                metric="||y_k - y_hat_k||_2 at every step, when V is at most this at the start",
                value=t.radius,
            ),
            depends_on=(holds,),
            sources=(source,),
            status="published",
        )
        method = Method(
            "ddma.monotone_hierarchy",
            sources=(source,),
            parameters={"rate": t.rate, "radius": t.radius},
        )
        abstract, concrete = _common_output_space(self.abstract, self.concrete)
        return Abstraction(concrete, abstract, relation, (holds, error), method)
