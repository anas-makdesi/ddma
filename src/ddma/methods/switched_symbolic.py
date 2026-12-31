"""Symbolic models of incrementally stable switched systems (Girard, Pola and Tabuada 2010).

Catalogue #21 of ddma's abstraction plan (wave 3). A switched system
:math:`\\dot x = f_p(x)`, :math:`p \\in P = \\{1, \\dots, m\\}`, whose modes forget their
initial states (incremental stability) has a finite symbolic model on a lattice of the state
space that is approximately bisimilar to its sampled version, with the modes as the shared
labels. With a common incremental Lyapunov function every switching signal is allowed
(`girard2010approximately` Thm. 4.1); with one function per mode, switching is restricted by
a dwell time and the model records the current mode and the time since the last switch
(Thm. 4.2).

Notation (ddma notation table; source symbols in brackets)
-----------------------------------------------------------

- :math:`F_p(x)`: the flow :math:`\\mathbf x(\\tau, x, p)` of mode :math:`p` over one
  sampling period :math:`\\tau` [:math:`\\tau_s`] (continuous time), or the step map of mode
  :math:`p` (discrete time, ddma's analogue).
- :math:`V_p(x, x') = \\|x - x'\\|_{P_p} = \\sqrt{(x - x')^\\top P_p (x - x')}`: quadratic
  incremental Lyapunov function of mode :math:`p` (one :math:`P` for all modes: common), with
  :math:`\\underline\\alpha = \\min_p \\sqrt{\\lambda_{\\min}(P_p)}`,
  :math:`\\overline\\alpha = \\max_p \\sqrt{\\lambda_{\\max}(P_p)}`, :math:`\\gamma =
  \\overline\\alpha` ((2.8) by the triangle inequality), :math:`\\kappa` the smallest decay
  rate over the modes, and :math:`\\mu = \\max_{p, p'} \\sqrt{\\lambda_{\\max}(P_{p'}^{-1}
  P_p)}`, the smallest :math:`\\mu` with :math:`V_p \\le \\mu V_{p'}` (2.5).
- :math:`[\\mathbb R^n]_\\eta`: the lattice of spacing :math:`2\\eta/\\sqrt n`, whose balls of
  radius :math:`\\eta` cover :math:`\\mathbb R^n`; :math:`\\varepsilon`: precision;
  :math:`N`: dwell time in sampling periods (:math:`\\tau_d = N\\tau`).

The results (theory register R-0044)
------------------------------------

`girard2010approximately` Thm. 4.1 (common :math:`V`): if

.. math:: \\eta \\le \\min\\{\\gamma^{-1}((1 - e^{-\\kappa\\tau})\\underline\\alpha(\\varepsilon)),
   \\ \\overline\\alpha^{-1}(\\underline\\alpha(\\varepsilon))\\} \\qquad (4.1)

then :math:`R = \\{(x, q) : V(x, q) \\le \\underline\\alpha(\\varepsilon)\\}` is an
:math:`\\varepsilon`-approximate bisimulation relation between :math:`T_\\tau(\\Sigma)` and the
lattice model :math:`T_{\\tau,\\eta}(\\Sigma)` (transitions to lattice points within
:math:`\\eta` of :math:`F_p(q)`). Thm. 4.2 (multiple :math:`V_p`, dwell time
:math:`\\tau_d = N\\tau > \\log\\mu / \\kappa`): if

.. math:: \\eta \\le \\min\\Big\\{\\gamma^{-1}\\Big(\\frac{1/\\mu - e^{-\\kappa\\tau_d}}{1 -
   e^{-\\kappa\\tau_d}}(1 - e^{-\\kappa\\tau})\\underline\\alpha(\\varepsilon)\\Big),\\
   \\overline\\alpha^{-1}(\\underline\\alpha(\\varepsilon))\\Big\\} \\qquad (4.3)

then :math:`R = \\{((x, p, i), (q, p, i)) : V_p(x, q) \\le \\delta_i\\}` with
:math:`\\delta_0 = \\underline\\alpha(\\varepsilon)`, :math:`\\delta_{i+1} = e^{-\\kappa\\tau}
\\delta_i + \\gamma(\\eta)` (4.4) is an :math:`\\varepsilon`-approximate bisimulation
relation; states :math:`(x, p, i)` carry the mode and the periods since the last switch
(:math:`i \\le N - 1`, switching allowed only at :math:`i = N - 1`). (4.3) with
:math:`\\mu = 1` is (4.1).

What ddma computes, and what is its own [elementary] step
---------------------------------------------------------

- :func:`switched_certificate`: the :math:`P_p` by SDP (CVXPY) from each mode's Jacobian,
  given as a matrix (affine mode) or interval bounds (vertex LMIs as in
  :mod:`ddma.methods.incremental_stability`, R-0042 "What ddma adds"), or checks given matrices; the
  rates and :math:`\\mu` are always recomputed by eigenvalues.
- The symbolic model keeps the transition to the nearest lattice point only (one transition
  per state and mode); the proofs use only that the target lies within :math:`\\eta` of
  :math:`F_p(q)` [elementary]. The lattice is restricted to a box (the source's compact
  :math:`C`, Sec. 4 end); transitions that leave it are dropped, so the bisimulation is
  two-sided only when none leaves.
- Discrete time (ddma's analogue, not in the source): :math:`e^{-\\kappa\\tau}` becomes the
  largest contraction factor :math:`c` of the step maps in their metrics and
  :math:`e^{-\\kappa\\tau_d}` becomes :math:`c^N`; the source's proofs go through unchanged
  [elementary].
- :func:`switched_safety_controller`: the maximal safety controller of the symbolic model
  for the lattice points whose :math:`\\varepsilon`-ball lies in the safe box (and outside
  the avoid boxes), i.e. for the :math:`\\varepsilon`-contraction :math:`C_\\varepsilon(O_s)`
  of the safe set, refined statically through :math:`R`: `girard2012controller` Thm. 3.6
  (:math:`\\mathcal S_1(x) = \\mathcal S_2(R(x))`, for any two
  :math:`\\varepsilon`-approximately bisimilar systems with shared labels, the setting of
  `girard2010approximately` Def. 3.2). ddma applies the modes of one related winning point, a
  non-empty part of :math:`\\mathcal S_1(x)`, which is again a safety controller (Lemma 3.2)
  [elementary].
- :func:`switched_reach_controller`: reach-avoid. The reach-avoid fixed point of the symbolic
  model for :math:`(C_\\varepsilon(O_s), C_\\varepsilon(O_t))` gives each winning symbolic
  state its worst-case number of steps :math:`J_2(q)` to the target under the controller of
  the fixed point; the concrete controller takes the modes of a related symbolic state with
  the smallest :math:`J_2` (`girard2012controller` Thm. 4.4, (4.2)), and from :math:`x` the
  target is entered within :math:`\\min_{q \\in R(x)} J_2(q)` steps without leaving
  :math:`O_s` ((4.3)).

Status: ``published`` in the source's setting (continuous time, every mode affine with its
Jacobian a single matrix, bounds on all of :math:`\\mathbb R^n`, a flow error the caller
declares certified), together with the two [elementary] model steps above (nearest point,
bounded domain), which hold for every model; otherwise
``new_unproven``. The common-function safety and reach-avoid controllers carry the model's
status; the dwell-counter ones are ``new_unproven``, because ddma labels the transitions of
the :math:`(x, p, i)` systems by the next mode where the source labels them by the current
one (an [elementary] step not in the source)
(`girard2012controller` Thm. 3.6 and 4.4 need nothing beyond the relation; the bounded
domain only removes symbolic transitions, which those proofs never use [elementary]).
Temporal-logic goals (Büchi, automata): no published theorem refines such a controller
statically for these models; :func:`ddma.core.tracking_controller` gives a controller that
tracks a related symbolic state (memory) through :meth:`SwitchedSymbolicModel.relation`,
whose witness and interface the model now carries (theory register R-0057, R-0058;
``new_unproven``).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from ..core import Box, Citation, Guarantee
from ..core.finite_model.finite import DeterministicTransitions
from ..core.guarantee.guarantees import Assumption, RelationHolds, SpecificationSatisfied
from ..core.relation.goals import ask_carry_over
from ..core.relation.relations import (
    BallWitness,
    Distance,
    InputPoints,
    Precision,
    Relation,
    StateInputPoints,
)
from ..core.system.exponential import linear_flow
from .incremental_stability import (
    MAX_VERTICES,
    IncrementalCertificate,
    _feasible,
    _rates,
    _sym,
    interval_vertices,
)

__all__ = [
    "affine_flow",
    "SwitchedCertificate",
    "switched_certificate",
    "SwitchedSymbolicModel",
    "build_switched_model",
    "affine_modes",
    "mode_flows",
    "CommonSafetyController",
    "DwellSafetyController",
    "switched_safety_controller",
    "CommonReachController",
    "DwellReachController",
    "switched_reach_controller",
]

GPT10 = "girard2010approximately"
GIR12 = "girard2012controller"
TOL = 1e-12


def affine_flow(A, b, tau: float) -> Callable:
    """The exact flow of :math:`\\dot x = A x + b` over ``tau`` as a step map
    ``step(X) -> X+`` on rows (matrix exponential)."""
    A = np.atleast_2d(np.asarray(A, float))
    n = A.shape[0]
    b = np.zeros(n) if b is None else np.asarray(b, float).reshape(n)
    Phi, _, c = linear_flow(A, tau, c=b)

    def step(X):
        return np.atleast_2d(np.asarray(X, float)) @ Phi.T + c

    step.Phi, step.offset = Phi, c
    return step


def _mode_vertices(mode, max_vertices):
    if isinstance(mode, (tuple, list)) and len(mode) == 2 and np.ndim(mode[0]) == 2:
        return interval_vertices(mode[0], mode[1], max_vertices)
    J = np.atleast_2d(np.asarray(mode, float))
    return J[None]


@dataclass(frozen=True, eq=False)
class SwitchedCertificate:
    """Checked quadratic incremental Lyapunov functions :math:`V_p(x, x') = \\|x - x'\\|_{P_p}`
    of the modes (:func:`switched_certificate`).

    - ``P``: one positive definite matrix per mode (all equal: a common function);
    - ``time``: ``"continuous"`` (``rates`` are decay rates :math:`\\kappa_p > 0`) or
      ``"discrete"`` (contraction factors :math:`c_p < 1` of the step maps);
    - ``n_vertices``: vertices of each mode's Jacobian bounds (1: affine mode);
    - ``region``: box where the Jacobian bounds hold (``None``: all of :math:`\\mathbb R^n`);
    - ``method``: ``"sdp"`` or ``"given"``; ``info``: solver details."""

    P: tuple
    time: str
    rates: np.ndarray
    n_vertices: tuple
    region: Box | None
    method: str
    info: dict = field(default_factory=dict)

    @property
    def n_modes(self) -> int:
        """Number of modes :math:`m`."""
        return len(self.P)

    @property
    def common(self) -> bool:
        """Whether one matrix serves all modes (a common Lyapunov function, Thm. 4.1)."""
        return all(np.array_equal(self.P[0], Q) for Q in self.P[1:])

    @property
    def rate(self) -> float:
        """:math:`\\kappa = \\min_p \\kappa_p` (continuous) or :math:`c = \\max_p c_p`."""
        return float(np.min(self.rates) if self.time == "continuous" else np.max(self.rates))

    @property
    def alpha_lo(self) -> float:
        """:math:`\\underline\\alpha = \\min_p \\sqrt{\\lambda_{\\min}(P_p)}`."""
        return float(min(np.sqrt(np.linalg.eigvalsh(Q)[0]) for Q in self.P))

    @property
    def alpha_hi(self) -> float:
        """:math:`\\overline\\alpha = \\max_p \\sqrt{\\lambda_{\\max}(P_p)}`; also
        :math:`\\gamma`."""
        return float(max(np.sqrt(np.linalg.eigvalsh(Q)[-1]) for Q in self.P))

    @property
    def gamma(self) -> float:
        """:math:`\\gamma` of (2.8): :math:`|V_p(x, y) - V_p(x, z)| \\le \\gamma\\|y - z\\Vert`."""
        return self.alpha_hi

    @property
    def mu(self) -> float:
        """:math:`\\mu = \\max_{p, p'} \\sqrt{\\lambda_{\\max}(P_{p'}^{-1} P_p)}` (2.5); 1 for a
        common function."""
        if self.common:
            return 1.0
        out = 1.0
        for Q in self.P:
            for R in self.P:
                lam = np.max(np.real(np.linalg.eigvals(np.linalg.solve(R, Q))))
                out = max(out, float(np.sqrt(max(lam, 0.0))))
        return out

    def norm(self, p: int, e) -> np.ndarray:
        """:math:`\\|e\\|_{P_p}` of each row of ``e`` (``p``: mode index from 0)."""
        E = np.atleast_2d(np.asarray(e, float))
        v = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", E, self.P[p], E), 0.0))
        return v[0] if np.ndim(e) == 1 else v

    def step_factor(self, tau: float | None = None) -> float:
        """Contraction of :math:`V_p` over one period: :math:`e^{-\\kappa\\tau}` or :math:`c`."""
        if self.time == "discrete":
            return self.rate
        if tau is None or tau <= 0:
            raise ValueError("continuous time needs the sampling time tau > 0")
        return float(np.exp(-self.rate * tau))

    def min_dwell(self, tau: float | None = None) -> int:
        """The smallest :math:`N` with :math:`f^N < 1/\\mu` (:math:`\\tau_d = N\\tau >
        \\log\\mu/\\kappa` in continuous time); 1 for a common function."""
        f, mu = self.step_factor(tau), self.mu
        if mu <= 1:
            return 1
        return int(np.floor(np.log(mu) / -np.log(f))) + 1

    def _ratio(self, tau, dwell):
        f, mu = self.step_factor(tau), self.mu
        fN = f**dwell
        if not fN < 1 / mu:
            return -np.inf
        return (1 / mu - fN) / (1 - fN) * (1 - f)

    def max_eta(self, eps: float, tau: float | None = None, dwell: int = 1) -> float:
        """The largest :math:`\\eta` of (4.3) (of (4.1) for a common function), with
        :math:`f` = :meth:`step_factor` for :math:`e^{-\\kappa\\tau}` and :math:`f^N` for
        :math:`e^{-\\kappa\\tau_d}`; ``-inf`` when the dwell time is too short."""
        r = self._ratio(tau, dwell)
        if r <= 0:
            return -np.inf
        a, A = self.alpha_lo, self.alpha_hi
        return float(min(r * a * eps / self.gamma, a * eps / A))

    def min_epsilon(self, eta: float, tau: float | None = None, dwell: int = 1) -> float:
        """The smallest :math:`\\varepsilon` with ``max_eta(eps) >= eta`` (``inf`` when the
        dwell time is too short)."""
        r = self._ratio(tau, dwell)
        if r <= 0:
            return float("inf")
        a, A = self.alpha_lo, self.alpha_hi
        return float(max(self.gamma * eta / (r * a), A * eta / a))

    def levels(self, eps: float, eta: float, tau: float | None = None, dwell: int = 1):
        """:math:`\\delta_0, \\dots, \\delta_N` of (4.4)."""
        f = self.step_factor(tau)
        d = [self.alpha_lo * eps]
        for _ in range(dwell):
            d.append(f * d[-1] + self.gamma * eta)
        return np.array(d)

    def incremental(self) -> IncrementalCertificate:
        """The common function as an
        :class:`~ddma.methods.incremental_stability.IncrementalCertificate`
        (rate :math:`\\kappa` or :math:`c`, no input gain), for the lattice machinery of
        :mod:`ddma.methods.incremental_stability`."""
        if not self.common:
            raise ValueError("only a common Lyapunov function is an incremental certificate")
        return IncrementalCertificate(
            self.P[0], self.time, self.rate, 0.0, self.region, int(sum(self.n_vertices)),
            self.method, dict(self.info), distance="2",
        )  # fmt: skip

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "switched_certificate",
            "P": [Q.tolist() for Q in self.P],
            "time": self.time,
            "rates": [float(r) for r in self.rates],
            "mu": self.mu,
            "n_vertices": list(self.n_vertices),
            "method": self.method,
        }


def _best_common(V, time, tau, solver, cp, n_rates=8):
    if time == "discrete":
        lo = max(max(abs(np.linalg.eigvals(J))) for J in V)
        hi = 1.0
        if lo >= 1 or _feasible(V, 1 - 1e-9, time, cp, solver) is None:
            raise ValueError("no common quadratic metric in which every mode contracts")
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if _feasible(V, mid, time, cp, solver) is None else (lo, mid)
        rates = hi + (1 - hi) * np.linspace(0.0, 0.9, n_rates) ** 1.5
    else:
        lo, hi = 0.0, min(-max(np.linalg.eigvals(J).real) for J in V)
        if hi <= 0 or _feasible(V, 1e-9 * max(1, hi), time, cp, solver) is None:
            raise ValueError("no common quadratic metric in which every mode contracts")
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if _feasible(V, mid, time, cp, solver) is None else (mid, hi)
        rates = lo * (1 - np.linspace(0.0, 0.9, n_rates) ** 1.5)
    cands = [Q for r in rates if (Q := _feasible(V, float(r), time, cp, solver, True)) is not None]
    if not cands:
        raise ValueError("the SDP found no metric")

    def score(Q):
        r = _rates(Q, V, time)
        w = np.linalg.eigvalsh(Q)
        f = r if time == "discrete" else (np.exp(-r * tau) if tau else None)
        return (1 - f) * np.sqrt(w[0] / w[-1]) if f is not None else r * np.sqrt(w[0] / w[-1])

    return max(cands, key=score), float(hi if time == "discrete" else lo)


def switched_certificate(
    modes: Sequence,
    *,
    time: str = "continuous",
    common: bool = True,
    P=None,
    region: Box | None = None,
    tau: float | None = None,
    solver: str | None = None,
    max_vertices: int = MAX_VERTICES,
) -> SwitchedCertificate:
    """Quadratic incremental Lyapunov functions of the modes (see the module).

    ``modes``: per mode the Jacobian of the vector field (continuous time) or step map
    (discrete time), as an (n, n) matrix (affine mode) or a pair ``(lo, hi)`` of interval
    bounds valid on ``region`` (``None``: on all of :math:`\\mathbb R^n`). ``P`` given (one
    matrix, or one per mode): checked only. Otherwise by SDP (``pip install ddma[sdp]``):
    ``common=True`` one :math:`P` for all modes (best common rate, then the candidate of
    largest :math:`(1 - f)\\underline\\alpha/\\overline\\alpha`); ``common=False`` one
    :math:`P_p` per mode (:func:`ddma.methods.incremental_stability.incremental_certificate` on each
    mode; :math:`\\mu` is whatever results). ``ValueError`` when a mode does not contract."""
    if time not in ("discrete", "continuous"):
        raise ValueError("time must be 'discrete' or 'continuous'")
    Vs = [_mode_vertices(md, max_vertices) for md in modes]
    if not Vs:
        raise ValueError("give at least one mode")
    n = Vs[0].shape[1]
    if any(V.shape[1:] != (n, n) for V in Vs):
        raise ValueError("every mode's Jacobian must be (n, n) with the same n")
    m = len(Vs)
    info: dict = {}
    if P is not None:
        Ps = [_sym(P)] * m if np.ndim(P) == 2 else [_sym(Q) for Q in P]
        if len(Ps) != m:
            raise ValueError("give one P, or one per mode")
        method = "given"
    else:
        try:
            import cvxpy as cp
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise ImportError("searching P needs CVXPY: pip install ddma[sdp]") from exc
        solver = solver or next(
            (s for s in ("CLARABEL", "SCS") if s in cp.installed_solvers()), None
        )
        method = "sdp"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if common:
                Q, best = _best_common(np.concatenate(Vs), time, tau, solver, cp)
                Ps, info = [Q] * m, {"solver": solver, "best_rate": best}
            else:
                from .incremental_stability import incremental_certificate

                Ps = [
                    incremental_certificate(
                        V.min(0), V.max(0), time=time, tau=tau, solver=solver, distance="2"
                    ).P
                    for V in Vs
                ]
                info = {"solver": solver}
    for Q in Ps:
        if np.linalg.eigvalsh(Q)[0] <= 0:
            raise ValueError("every P must be positive definite")
    rates = np.array([_rates(Q, V, time) for Q, V in zip(Ps, Vs)])
    if time == "discrete" and not np.all(rates < 1):
        raise ValueError(f"P does not certify contraction of every mode: factors {rates}")
    if time == "continuous" and not np.all(rates > 0):
        raise ValueError(f"P does not certify contraction of every mode: rates {rates}")
    return SwitchedCertificate(
        tuple(Ps), time, rates, tuple(len(V) for V in Vs), region, method, info
    )


@dataclass(eq=False)
class SwitchedSymbolicModel:
    """The finite symbolic model of a switched system on the lattice
    (:func:`build_switched_model`).

    ``points`` (N, n): lattice points in ``domain``; ``successor`` (N, m): index of the
    lattice point nearest to :math:`F_p(q)` (``-1``: it leaves the domain); ``dwell``
    :math:`N` (1 with a common function: the state is the lattice point alone; otherwise the
    symbolic state is :math:`(q, p, i)`, :math:`i < N`); ``eps``, ``eta``, ``tau``,
    ``flow_error`` (:math:`\\rho`; the lattice uses :math:`\\eta - \\rho`), ``certificate``.
    """

    points: np.ndarray
    successor: np.ndarray
    spacing: float
    origin_index: np.ndarray
    shape: tuple
    domain: Box
    eps: float
    eta: float
    switched: SwitchedCertificate
    dwell: int = 1
    tau: float | None = None
    flow_error: float = 0.0
    flow_error_certified: bool = False

    @property
    def inputs(self) -> np.ndarray:
        """The modes ``1..m`` as a column (the shared labels)."""
        return np.arange(1, self.n_modes + 1, dtype=float)[:, None]

    @property
    def n_modes(self) -> int:
        """Number of modes."""
        return self.successor.shape[1]

    @property
    def n_points(self) -> int:
        """Number of lattice points."""
        return len(self.points)

    @property
    def n_states(self) -> int:
        """Number of symbolic states (lattice points times modes times dwell counters when
        the model records them)."""
        if self.records_mode:
            return self.n_points * self.n_modes * self.dwell
        return self.n_points

    def finite_transitions(self, successor_sets: str = "union"):
        """The model as the shared finite contract (:class:`ddma.core.FiniteTransitions`).

        With a common function and no dwell counter (Thm. 4.1 setting) the states are the
        lattice points, the inputs the modes, one successor per pair (``-1``: leaves the
        domain). Otherwise (Thm. 4.2 setting) the state is :math:`(q, p, i)`, numbered
        ``(q * m + p) * N + i`` (``m`` modes, dwell ``N``), and the input is the mode of the
        next period: while :math:`i < N - 1` only :math:`p` is enabled and leads to
        :math:`(F_p(q), p, i + 1)`; at :math:`i = N - 1` mode :math:`p` leads to
        :math:`(F_p(q), p, N - 1)` and a mode :math:`r \\ne p` to :math:`(F_p(q), r, 0)`.
        Every synthesis function of ddma (:func:`ddma.safety`, :func:`ddma.reach_avoid`,
        :func:`ddma.generalized_buchi`, :func:`ddma.synthesis.omega.product_game` with labels
        the caller gives) accepts the model through it, at the symbolic level.
        ``successor_sets`` is accepted for the contract's interface and has no effect."""
        S = self.successor
        if not self.records_mode:
            return DeterministicTransitions(S)
        n_pts, m, N = len(self.points), self.n_modes, self.dwell
        succ = np.full((n_pts, m, N, m), -1, np.int64)
        for p in range(m):
            nxt = S[:, p]
            valid = nxt >= 0
            for i in range(N - 1):
                succ[valid, p, i, p] = (nxt[valid] * m + p) * N + i + 1
            for r in range(m):
                tgt = (nxt * m + p) * N + N - 1 if r == p else (nxt * m + r) * N
                succ[valid, p, N - 1, r] = tgt[valid]
        return DeterministicTransitions(succ.reshape(n_pts * m * N, m))

    @property
    def records_mode(self) -> bool:
        """Whether the symbolic state carries the mode and counter (Thm. 4.2)."""
        return not (self.switched.common and self.dwell == 1)

    def index_of(self, x) -> np.ndarray:
        """Flat index of the lattice point nearest to each row of ``x`` (``-1`` outside)."""
        x = np.atleast_2d(np.asarray(x, float))
        k = np.rint(x / self.spacing).astype(np.int64) - self.origin_index
        ok = np.all((k >= 0) & (k < np.array(self.shape)), axis=1)
        out = np.full(len(x), -1, dtype=np.int64)
        if ok.any():
            out[ok] = np.ravel_multi_index(tuple(k[ok].T), self.shape)
        return out

    def levels(self) -> np.ndarray:
        """:math:`\\delta_0, \\dots, \\delta_N` of (4.4)."""
        return self.switched.levels(self.eps, self.eta, self.tau, self.dwell)

    def is_published(self) -> bool:
        """Whether the relation rests on the source alone (see the module's Status)."""
        c = self.switched
        return (
            c.time == "continuous"
            and c.region is None
            and all(k == 1 for k in c.n_vertices)
            and self.flow_error_certified
        )

    def as_abstraction(self, system, mode_inputs=None):
        """The record view: a :class:`ddma.core.Abstraction` from the concrete discrete-time
        system ``system`` (the sampled switched system in continuous time; its input is the
        mode) to this model as a :class:`ddma.core.FiniteTransitionSystem` whose states
        output their lattice points, with :meth:`relation` and :attr:`guarantee` (R-0044).
        ``mode_inputs`` (m, k): the concrete input that selects each mode (default the mode
        numbers :attr:`inputs`). Only the setting of Thm. 4.1 (a common function, no dwell
        counter) has a record: with a dwell counter the symbolic state carries the mode and
        the concrete side would be the switched system with a dwell-time constraint, which
        is not a system record of ddma yet (ValueError). Nothing is recomputed.

        ``system`` may be a core :class:`~ddma.core.SwitchedSystem` (the controller chooses
        the mode, no other input): its input is the mode number, so ``mode_inputs`` defaults
        to the column of mode numbers :math:`0, \\dots, m - 1` (mode ``p`` of the model is
        the system's mode ``p``)."""
        from ..core import SwitchedSystem
        from ..core.guarantee._views import lattice_as_abstraction

        if isinstance(system, SwitchedSystem) and mode_inputs is None:
            _as_switched(system)
            if system.modes.n != self.n_modes:
                raise ValueError(f"the system has {system.modes.n} modes, the model {self.n_modes}")
            mode_inputs = np.arange(self.n_modes, dtype=float)[:, None]

        if self.records_mode:
            raise ValueError(
                "with a dwell counter (Thm. 4.2) the concrete side is the switched system with "
                "a dwell-time constraint, which has no system record yet"
            )
        inputs = self.inputs if mode_inputs is None else mode_inputs
        return lattice_as_abstraction(
            self, system, points=self.points, inputs=inputs, name="ddma.switched_symbolic",
            parameters={"eps": float(self.eps), "eta": float(self.eta),
                        "n_points": int(self.n_points), "n_modes": int(self.n_modes)},
        )  # fmt: skip

    def relation(self) -> Relation:
        """:math:`R` as a core :class:`~ddma.core.Relation`: an
        :math:`\\varepsilon`-approximate (alternating) simulation with the symbolic model on
        the left and the modes as shared labels, Euclidean state distance (the source's norm,
        `girard2010approximately` Sec. 1: "its Euclidean norm"); two-sided (the
        source's bisimulation) when no transition leaves the domain. The witness
        (:class:`~ddma.core.BallWitness`) is :math:`V(x, q) \\le \\underline\\alpha\\varepsilon`
        with a common function, and :math:`V_p(x, q) \\le \\delta_i` for the state
        :math:`(q, p, i)` with a dwell counter (numbered as in :meth:`finite_transitions`;
        the concrete mode and counter are those of the tracked state); the interface answers
        mode ``p`` by :attr:`inputs` ``[p]`` (:class:`~ddma.core.InputPoints`, F-67), and with
        a dwell counter the state :math:`(q, p, i)` by :attr:`inputs` ``[p]`` whatever the
        next mode is (:class:`~ddma.core.StateInputPoints`: the state flows with its mode,
        the abstract input picks the next period's mode)."""
        c = self.switched
        if self.records_mode:
            m, N = self.n_modes, self.dwell
            delta = self.levels()[:N]
            mode_of = np.repeat(np.arange(m), N)
            witness = BallWitness(
                self.points, np.tile(delta, m), P=np.asarray(c.P, float),
                which=mode_of, per_point=m * N,
            )  # fmt: skip
            interface = StateInputPoints(self.inputs, mode_of, m * N)
        else:
            witness = BallWitness(self.points, c.alpha_lo * self.eps, P=np.asarray(c.P[0], float))
            interface = InputPoints(self.inputs)
        return Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(float(self.eps)),
            witness=witness,
            interface=interface,
            two_sided=bool(np.all(self.successor >= 0)),
        )

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of :meth:`relation` (R-0044)."""
        c = self.switched
        thm = "Thm. 4.2" if self.records_mode else "Thm. 4.1"
        assumptions = [
            Assumption(
                "mode_jacobians",
                "each mode's Jacobian is the given matrix or lies in the given interval matrix "
                + ("on all of R^n" if c.region is None else "on the region box"),
                certified=False,
            ),
            Assumption(
                "certificate",
                f"V_p = ||x - x'||_(P_p), {'common' if c.common else 'one per mode'}, "
                f"{'rate kappa' if c.time == 'continuous' else 'contraction factor c'} "
                f"{c.rate:.6g}, mu {c.mu:.6g} (eigenvalues at every vertex)",
                parameters={"method": c.method},
            ),
            Assumption(
                "quantisation",
                f"eta = {self.eta:.6g} <= max_eta(eps = {self.eps:.6g}, N = {self.dwell}) = "
                f"{c.max_eta(self.eps, self.tau, self.dwell):.6g}",
            ),
            Assumption(
                "rounding",
                "floating-point rounding of the checks is not certified",
                certified=False,
            ),  # fmt: skip
        ]
        if self.records_mode:
            assumptions.append(
                Assumption(
                    "dwell_time",
                    f"switching only after N = {self.dwell} periods in a mode "
                    f"(f^N < 1/mu: {c.step_factor(self.tau) ** self.dwell:.4g} < "
                    f"{1 / c.mu:.4g})",
                )
            )
        if c.time == "continuous":
            assumptions.append(
                Assumption(
                    "flow_error",
                    f"the computed flow is within rho = {self.flow_error:.3g} of the true flow",
                    certified=self.flow_error_certified,
                )
            )
        if c.region is not None:
            assumptions.append(
                Assumption(
                    "region",
                    "related pairs stay in the region of the Jacobian bounds"
                    + (" over each sampling period" if c.time == "continuous" else ""),
                    certified=False,
                )
            )
        published = self.is_published()
        note = (
            "symbolic model of an incrementally stable switched system (Girard-Pola-Tabuada 2010)"
        )
        if not published:
            note += "; rests on ddma's [elementary] steps (R-0044 page)"
        return Guarantee(
            RelationHolds(self.relation()),
            assumptions=tuple(assumptions),
            sources=(Citation(GPT10, f"{thm}, Def. 3.2, Sec. 4"),),
            results=("R-0044",),
            status=None if published else "new_unproven",
            note=note,
        )


def build_switched_model(
    flows: Sequence[Callable],
    certificate: SwitchedCertificate,
    domain: Box,
    *,
    eps: float | None = None,
    eta: float | None = None,
    tau: float | None = None,
    dwell: int | None = None,
    flow_error: float = 0.0,
    flow_error_certified: bool = False,
    max_points: int = 5_000_000,
) -> SwitchedSymbolicModel:
    """The symbolic model on the lattice of ``domain`` (see the module).

    ``flows[p](X) -> X+``: the flow of mode ``p`` over ``tau`` (continuous time; e.g.
    :func:`affine_flow`) or its step map (discrete time), on rows. ``dwell`` :math:`N`
    (default: 1 for a common function, else :meth:`SwitchedCertificate.min_dwell`). Give
    ``eps`` (then the largest allowed :math:`\\eta`) or ``eta`` (then the smallest
    :math:`\\varepsilon`) or both (checked). ``flow_error`` :math:`\\rho`: the lattice uses
    :math:`\\eta - \\rho` (source, Sec. 4 end)."""
    c = certificate
    n = len(domain.lo)
    if c.P[0].shape[0] != n:
        raise ValueError("the certificate and the domain have different dimensions")
    if len(flows) != c.n_modes:
        raise ValueError("give one flow per mode")
    if c.time == "discrete":
        tau = None
    if dwell is None:
        dwell = c.min_dwell(tau)
    dwell = int(dwell)
    if dwell < 1:
        raise ValueError("dwell must be >= 1")
    if c._ratio(tau, dwell) <= 0:
        raise ValueError(f"dwell N = {dwell} too short: need f^N < 1/mu (N >= {c.min_dwell(tau)})")
    if eps is None and eta is None:
        raise ValueError("give eps or eta")
    if eta is None:
        eta = c.max_eta(eps, tau, dwell)
    elif eps is None:
        eps = c.min_epsilon(eta, tau, dwell)
    if eta > c.max_eta(eps, tau, dwell) * (1 + 1e-12):
        raise ValueError(f"eta = {eta:g} is above max_eta(eps) = {c.max_eta(eps, tau, dwell):g}")
    eta_l = eta - flow_error
    if eta_l <= 0:
        raise ValueError("flow_error must be below eta")
    h = 2.0 * eta_l / np.sqrt(n)
    k_lo = np.ceil(np.asarray(domain.lo, float) / h - 1e-9).astype(np.int64)
    k_hi = np.floor(np.asarray(domain.hi, float) / h + 1e-9).astype(np.int64)
    shape = tuple(int(v) for v in np.maximum(k_hi - k_lo + 1, 0))
    N = int(np.prod(shape))
    if N == 0:
        raise ValueError("no lattice point in the domain")
    if N > max_points:
        raise ValueError(f"{N} lattice points (max {max_points}); raise eta or eps")
    idx = np.array(np.unravel_index(np.arange(N), shape)).T + k_lo
    points = idx * h
    model = SwitchedSymbolicModel(
        points, np.empty((N, c.n_modes), np.int64), h, k_lo, shape, domain, float(eps),
        float(eta), c, dwell, tau, float(flow_error), bool(flow_error_certified),
    )  # fmt: skip
    for p, F in enumerate(flows):
        model.successor[:, p] = model.index_of(np.asarray(F(points), float).reshape(N, n))
    return model


def _as_switched(system):
    """``system`` as a core :class:`~ddma.core.SwitchedSystem` whose controller chooses the
    mode (refused otherwise: the source's modes are the controller's labels)."""
    from ..core import SwitchedSystem

    if not isinstance(system, SwitchedSystem):
        raise TypeError("give a ddma.core.SwitchedSystem (SwitchedSystem.from_inputs reads a "
                        "system whose finite input set lists the modes)")  # fmt: skip
    if system.chosen_by != "control" or system.n_u != 0:
        raise ValueError("the modes must be the only input, chosen by the controller "
                         "(Girard, Pola and Tabuada 2010, Sec. 4)")  # fmt: skip
    return system


def mode_flows(system, tau: float | None = None) -> list:
    """One step map per mode of the core switched system ``system`` (controller chooses
    the mode, no other control input), as :func:`build_switched_model` takes them: in
    discrete time each mode's ``step`` (with the disturbance at zero); in continuous time,
    for modes that are :class:`~ddma.core.LinearSystem` records :math:`\\dot x = A_m x + c_m`,
    the exact flow over ``tau`` (:func:`affine_flow`)."""
    from ..core import LinearSystem

    S = _as_switched(system)
    if S._discrete:
        return [(lambda P, s=s: np.asarray(s.step(np.atleast_2d(P), None), float))
                for s in S.systems]  # fmt: skip
    if tau is None:
        raise ValueError("a continuous-time switched system needs the period tau")
    if not all(isinstance(s, LinearSystem) for s in S.systems):
        raise TypeError("continuous-time flows are exact only for affine (LinearSystem) modes; "
                        "discretize the switched system first")  # fmt: skip
    return [affine_flow(s.A, s.c, tau) for s in S.systems]


def affine_modes(system, domain: Box, *, n_check: int = 8, seed: int = 0, rtol: float = 1e-9):
    """Per mode of the core switched system ``system``: the matrix and offset
    :math:`(\\Phi_m, o_m)` of its step map (discrete time), or :math:`(A_m, b_m)` of its
    vector field :math:`\\dot x = A_m x + b_m` (continuous time, with the disturbance at
    zero), read from :math:`n + 1` evaluations at the centre of ``domain`` and its
    half-widths and checked on ``n_check`` seeded random points of ``domain`` (ValueError
    when a mode is not affine there, to relative tolerance ``rtol``). Modes that are
    :class:`~ddma.core.LinearSystem` records could be read directly; evaluating keeps the
    rule the same for every point system. In continuous time the pairs are what
    :func:`switched_certificate` (``time="continuous"``) and :func:`affine_flow` take."""
    S = _as_switched(system)
    if S._discrete:
        maps = mode_flows(S)
    else:
        maps = [(lambda P, s=s: np.asarray(s.rhs(np.atleast_2d(P), None), float))
                for s in S.systems]  # fmt: skip
    lo, hi = np.asarray(domain.lo, float), np.asarray(domain.hi, float)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(hi > lo)):
        raise ValueError("affine_modes needs a bounded domain box with positive widths")
    c, w = (lo + hi) / 2, (hi - lo) / 2
    test = np.random.default_rng(seed).uniform(lo, hi, (n_check, len(c)))
    out = []
    for m, F in enumerate(maps):
        Y = F(np.vstack([c, c + np.diag(w)]))
        Phi = ((Y[1:] - Y[0]) / w[:, None]).T
        off = Y[0] - Phi @ c
        res = np.abs(F(test) - (test @ Phi.T + off)).max()
        if not (np.all(np.isfinite(Y)) and res <= rtol * (1 + np.abs(Y).max())):
            raise ValueError(
                f"mode {S.modes.name(m)} is not affine on the domain (residual {res:.3g})"
            )
        out.append((Phi, off))
    return out


def _safe_points(model, safe: Box, avoid: Sequence[Box] = ()):
    pts, e = model.points, model.eps
    ok = np.all(
        (pts - e >= np.asarray(safe.lo, float)) & (pts + e <= np.asarray(safe.hi, float)), 1
    )
    reg = model.switched.region
    if reg is not None:
        ok &= np.all(
            (pts - e >= np.asarray(reg.lo, float)) & (pts + e <= np.asarray(reg.hi, float)), 1
        )
    for B in avoid:  # Euclidean distance from q to the avoid box must exceed eps
        d = np.maximum(np.maximum(np.asarray(B.lo, float) - pts, pts - np.asarray(B.hi, float)), 0)
        ok &= np.sqrt((d**2).sum(1)) > e
    return ok


def _check_mode(model, mode, i=None):
    if not (1 <= int(mode) <= model.n_modes):
        raise ValueError(f"mode must be in 1..{model.n_modes}, got {mode}")
    if i is not None and not (0 <= int(i) < model.dwell):
        raise ValueError(f"the counter i must be in 0..{model.dwell - 1}, got {i}")


class _Witness:
    """Exact nearest winning lattice point in the metric :math:`V_p` (a k-d tree on
    :math:`P_p^{1/2} q` over the winning points; :math:`V_p(x, q) = \\|P_p^{1/2}(x - q)\\|`)."""

    def __init__(self, model, p: int, win: np.ndarray):
        from scipy.spatial import cKDTree

        w, V = np.linalg.eigh(model.switched.P[p])
        self.L = (V * np.sqrt(w)) @ V.T
        self.idx = np.flatnonzero(win)
        self.tree = cKDTree(model.points[self.idx] @ self.L) if len(self.idx) else None

    def __call__(self, X, lim: float) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        out = np.full(len(X), -1, np.int64)
        if self.tree is None or not len(X):
            return out
        d, j = self.tree.query(X @ self.L)
        ok = d <= lim * (1 + 1e-12)
        out[ok] = self.idx[j[ok]]
        return out


@dataclass(eq=False)
class CommonSafetyController:
    """The maximal safety controller of a common-function model (Thm. 4.1 setting, no mode
    memory; :func:`switched_safety_controller`), refined through :math:`R`.

    ``winning`` (N,): winning lattice points; ``allowed`` (N, m): modes that keep a winning
    point winning. :meth:`contains` is the related set :math:`\\{x : \\exists q \\text{
    winning}, V(x, q) \\le \\underline\\alpha\\varepsilon\\}` (exact nearest-point search in
    the metric); :meth:`safe_input` gives an allowed mode of the
    witness; :meth:`lazy_mode` keeps the current mode when it is allowed."""

    model: SwitchedSymbolicModel
    safe: Box
    avoid: tuple
    winning: np.ndarray
    allowed: np.ndarray
    iterations: int

    def __post_init__(self):
        self._lim = self.model.switched.alpha_lo * self.model.eps
        self._search = _Witness(self.model, 0, self.winning)

    @property
    def n_winning(self) -> int:
        """Number of winning lattice points."""
        return int(self.winning.sum())

    def witness(self, x) -> np.ndarray:
        """A related winning lattice index for each row of ``x`` (``-1``: none)."""
        X = np.atleast_2d(np.asarray(x, float))
        maybe = np.all((X >= self.safe.lo) & (X <= self.safe.hi), axis=1)
        out = np.full(len(X), -1, np.int64)
        idx = np.flatnonzero(maybe)
        out[idx] = self._search(X[idx], self._lim)
        return out

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` is related to a winning lattice point."""
        return self.witness(x) >= 0

    def safe_input(self, x) -> np.ndarray:
        """An allowed mode (``1..m``, as a column) of a related winning point; NaN where none."""
        q = self.witness(x)
        out = np.full((len(q), 1), np.nan)
        ok = q >= 0
        out[ok, 0] = np.argmax(self.allowed[q[ok]], axis=1) + 1
        return out

    def safe_inputs(self, x):
        """``(u, has)`` for all rows of ``x`` at once: :meth:`safe_input` and whether a
        row has a related winning point (the comparison's batched check)."""
        q = self.witness(x)
        u = np.full((len(q), 1), np.nan)
        has = q >= 0
        u[has, 0] = np.argmax(self.allowed[q[has]], axis=1) + 1
        return u, has

    def __call__(self, x):
        return self.safe_input(x)

    def lazy_mode(self, x, mode: int) -> int:
        """The mode for the next period from ``x`` when ``mode`` is in use: kept when allowed
        (the source's lazy strategy, Sec. 5.1), else the first allowed; 0 when ``x`` is not
        related to a winning point."""
        _check_mode(self.model, mode)
        q = int(self.witness(np.asarray(x, float)[None])[0])
        if q < 0:
            return 0
        ok = self.allowed[q]
        return int(mode) if ok[int(mode) - 1] else int(np.argmax(ok)) + 1

    @property
    def guarantee(self) -> Guarantee:
        """:class:`SpecificationSatisfied` (safety) from :meth:`contains` with any allowed
        mode of a related winning point: `girard2012controller` Thm. 3.6 (static refinement
        :math:`\\mathcal S_1(x) = \\mathcal S_2(R(x))` for the contracted safe set); carries
        the model's status (R-0044 page)."""
        return Guarantee(
            SpecificationSatisfied("safety"),
            sources=(Citation(GIR12, "Thm. 3.6, Lemma 3.2"), Citation(GPT10, "Thm. 4.1")),
            depends_on=(self.model.guarantee,),
            results=("R-0044",),
            note="static refinement through R (Girard 2012 Thm. 3.6) for the safe set "
            "contracted by eps; the modes of one related winning lattice point are a "
            "non-empty part of S_1(x), again a safety controller by Lemma 3.2 [elementary]",
        )


_NEXT_MODE_LABELS = (
    "; NEW, UNPROVEN as a whole: girard2010approximately labels the transitions of the "
    "(x, p, i) systems by the CURRENT mode and leaves the next mode nondeterministic, while "
    "ddma labels them by the NEXT mode so the controller can choose it; the relabelled "
    "systems are again related (same states, same relation, the next mode is part of the "
    "successor) [elementary, not in the source]"
)


@dataclass(eq=False)
class DwellSafetyController:
    """The maximal safety controller of a model with modes and dwell counters (Thm. 4.2
    setting; :func:`switched_safety_controller`).

    ``winning`` (N_points, m, N): winning symbolic states :math:`(q, p, i)`; ``allowed``
    (N_points, m, m): at :math:`i = N - 1`, the next modes :math:`p'` that keep
    :math:`(q, p, N - 1)` winning (before, the mode is forced). The concrete state is
    :math:`(x, p, i)`: :meth:`witness` finds a winning :math:`q` with :math:`V_p(x, q) \\le
    \\delta_i`; :meth:`next_mode` is the lazy choice (keep the mode when allowed)."""

    model: SwitchedSymbolicModel
    safe: Box
    avoid: tuple
    winning: np.ndarray
    allowed: np.ndarray
    iterations: int

    def __post_init__(self):
        self._delta = self.model.levels()
        self._search: dict = {}

    @property
    def n_winning(self) -> int:
        """Number of winning symbolic states :math:`(q, p, i)`."""
        return int(self.winning.sum())

    def witness(self, x, mode: int, i: int = 0) -> np.ndarray:
        """A winning lattice index :math:`q` with :math:`V_p(x, q) \\le \\delta_i` for each
        row of ``x`` in the concrete state ``(x, mode, i)`` (``mode`` in ``1..m``); ``-1``
        if none."""
        _check_mode(self.model, mode, i)
        p, i = int(mode) - 1, int(i)
        X = np.atleast_2d(np.asarray(x, float))
        if (p, i) not in self._search:
            self._search[(p, i)] = _Witness(self.model, p, self.winning[:, p, i])
        return self._search[(p, i)](X, self._delta[i])

    def contains(self, x, mode: int, i: int = 0) -> np.ndarray:
        """Whether each row of ``x`` (with mode and counter) is related to a winning state."""
        return self.witness(x, mode, i) >= 0

    def next_mode(self, x, mode: int, i: int) -> int:
        """The mode for the next period from the concrete state ``(x, mode, i)``: forced
        while :math:`i < N - 1`; at :math:`i = N - 1` the current mode if allowed, else the
        first allowed one. ``0`` when no winning state is related."""
        q = int(self.witness(np.asarray(x, float)[None], mode, i)[0])
        if q < 0:
            return 0
        if i < self.model.dwell - 1:
            return int(mode)
        ok = self.allowed[q, int(mode) - 1]
        return int(mode) if ok[int(mode) - 1] else int(np.argmax(ok)) + 1

    @property
    def guarantee(self) -> Guarantee:
        """Safety from :meth:`contains` under :meth:`next_mode`: `girard2012controller`
        Thm. 3.6 on the states :math:`(x, p, i)` of `girard2010approximately` Thm. 4.2;
        new and unproven as a whole, because ddma labels the transitions by the next mode
        where the source labels them by the current one (R-0044 page)."""
        return Guarantee(
            SpecificationSatisfied("safety"),
            sources=(Citation(GIR12, "Thm. 3.6, Lemma 3.2"), Citation(GPT10, "Thm. 4.2")),
            depends_on=(self.model.guarantee,),
            results=("R-0044",),
            note="static refinement through R on (x, p, i) (Girard 2012 Thm. 3.6) for the safe "
            "set contracted by eps; the modes of one related winning (q, p, i) are a "
            "non-empty part of S_1, again a safety controller by Lemma 3.2 [elementary]"
            + _NEXT_MODE_LABELS,
            status="new_unproven",
        )


def switched_safety_controller(model: SwitchedSymbolicModel, safe: Box, avoid: Sequence[Box] = ()):
    """The maximal safety controller of ``model`` for the lattice points whose
    :math:`\\varepsilon`-ball lies in the box ``safe`` (and in the certificate's region) and
    misses every box in ``avoid`` (greatest fixed point). Returns a
    :class:`CommonSafetyController` (common function, no counters) or a
    :class:`DwellSafetyController`."""
    ask_carry_over("safety", model)
    ok = _safe_points(model, safe, avoid)
    m, N = model.n_modes, model.dwell
    T = model.finite_transitions()
    if not model.records_mode:
        res = T.safety(ok)
        return CommonSafetyController(
            model, safe, tuple(avoid), res.winning, res.allowed, res.iterations
        )
    res = T.safety(np.repeat(ok, m * N))
    W = res.winning.reshape(len(ok), m, N)
    allowed = res.allowed.reshape(len(ok), m, N, m)[:, :, N - 1, :]
    it = res.iterations
    return DwellSafetyController(model, safe, tuple(avoid), W, allowed, it)


def _target_points(model, target: Box) -> np.ndarray:
    """Lattice points whose :math:`\\varepsilon`-ball lies in the box ``target``
    (:math:`C_\\varepsilon(O_t)`, Euclidean ball)."""
    pts, e = model.points, model.eps
    return np.all(
        (pts - e >= np.asarray(target.lo, float)) & (pts + e <= np.asarray(target.hi, float)), 1
    )


class _Related:
    """All winning lattice points within ``lim`` of each row in the metric :math:`V_p` (a
    k-d tree ball query on :math:`P_p^{1/2} q`), and among them one with the smallest value."""

    def __init__(self, model, p: int, win: np.ndarray, value: np.ndarray):
        from scipy.spatial import cKDTree

        w, V = np.linalg.eigh(model.switched.P[p])
        self.L = (V * np.sqrt(w)) @ V.T
        self.idx = np.flatnonzero(win)
        self.val = np.asarray(value, float)[self.idx]
        self.tree = cKDTree(model.points[self.idx] @ self.L) if len(self.idx) else None

    _CHUNK = 4096

    def __call__(self, X, lim: float):
        """``(best, bound)``: the index of a related winning point with the smallest value
        (``-1``: none) and that value (``inf``: none). Rows are queried in chunks so the
        ball lists stay small."""
        X = np.atleast_2d(np.asarray(X, float))
        best = np.full(len(X), -1, np.int64)
        bound = np.full(len(X), np.inf)
        if self.tree is None or not len(X):
            return best, bound
        for a in range(0, len(X), self._CHUNK):
            hits = self.tree.query_ball_point(X[a : a + self._CHUNK] @ self.L, lim * (1 + 1e-12))
            for r, h in enumerate(hits, start=a):
                if h:
                    h = np.asarray(h, np.int64)
                    j = h[np.argmin(self.val[h])]
                    best[r], bound[r] = self.idx[j], self.val[j]
        return best, bound

    def near(self, X, lim: float) -> np.ndarray:
        """Whether some winning point lies within ``lim`` of each row (one nearest-point
        query per row, no ball lists)."""
        X = np.atleast_2d(np.asarray(X, float))
        if self.tree is None or not len(X):
            return np.zeros(len(X), bool)
        d, _ = self.tree.query(X @ self.L, k=1)
        return d <= lim * (1 + 1e-12)


def _reach_guarantee(model, thm: str, note: str, status=None) -> Guarantee:
    return Guarantee(
        SpecificationSatisfied("reach_avoid"),
        sources=(Citation(GIR12, "Thm. 4.4, (4.2), (4.3)"), Citation(GPT10, thm)),
        depends_on=(model.guarantee,),
        results=("R-0044",),
        note=note,
        status=status,
    )


@dataclass(eq=False)
class CommonReachController:
    """Reach-avoid controller of a common-function model (Thm. 4.1 setting), refined as in
    `girard2012controller` Thm. 4.4 (:func:`switched_reach_controller`).

    ``winning`` (N,): lattice points that reach the contracted target inside the contracted
    safe set; ``value`` (N,): their worst-case number of steps :math:`J_2(q)` under the
    controller of the fixed point (``inf`` outside ``winning``); ``allowed`` (N, m): the modes
    whose successor has a smaller value. :meth:`entry_bound` is :math:`\\tilde J(x) =
    \\min_{q \\in R(x)} J_2(q)` ((4.3)); :meth:`reach_input` gives a mode allowed at a related
    point with that value ((4.2))."""

    model: SwitchedSymbolicModel
    safe: Box
    target: Box
    avoid: tuple
    winning: np.ndarray
    value: np.ndarray
    allowed: np.ndarray
    iterations: int | None

    def __post_init__(self):
        self._lim = self.model.switched.alpha_lo * self.model.eps
        self._search = _Related(self.model, 0, self.winning, self.value)

    @property
    def n_winning(self) -> int:
        """Number of winning lattice points."""
        return int(self.winning.sum())

    def witness(self, x) -> np.ndarray:
        """For each row of ``x``, a related winning lattice index with the smallest value
        (``-1``: none)."""
        return self._search(x, self._lim)[0]

    def entry_bound(self, x) -> np.ndarray:
        """:math:`\\tilde J(x)`: the concrete system under :meth:`reach_input` enters the
        target within this many steps, staying in the safe set (``inf``: no guarantee)."""
        return self._search(x, self._lim)[1]

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` is related to a winning lattice point."""
        return self._search.near(x, self._lim)

    def reach_input(self, x) -> np.ndarray:
        """An allowed mode (``1..m``, as a column) of the related winning point with the
        smallest value; NaN where none, or where that point is in the target (value 0: the
        concrete state is then in the target)."""
        q = self.witness(x)
        out = np.full((len(q), 1), np.nan)
        ok = q >= 0
        ok[ok] = self.allowed[q[ok]].any(axis=1)
        out[ok, 0] = np.argmax(self.allowed[q[ok]], axis=1) + 1
        return out

    def __call__(self, x):
        return self.reach_input(x)

    @property
    def guarantee(self) -> Guarantee:
        """:class:`SpecificationSatisfied` (reach-avoid) from :meth:`contains`, within
        :meth:`entry_bound` steps: `girard2012controller` Thm. 4.4; carries the model's
        status (R-0044 page)."""
        return _reach_guarantee(
            self.model,
            "Thm. 4.1",
            "static refinement (4.2) of Girard 2012 Thm. 4.4 for the safe and target sets "
            "contracted by eps; one allowed mode of the minimising related point is a "
            "non-empty part of S_1(x), and the proof of (4.3) holds for each mode of S_1(x) "
            "[elementary]",
        )


@dataclass(eq=False)
class DwellReachController:
    """Reach-avoid controller of a model with modes and dwell counters (Thm. 4.2 setting),
    refined as in `girard2012controller` Thm. 4.4 on the states :math:`(x, p, i)`
    (:func:`switched_reach_controller`).

    ``winning``, ``value`` (N_points, m, N); ``allowed`` (N_points, m, N, m): the next modes
    that lower the value (while :math:`i < N - 1` only the current mode is enabled)."""

    model: SwitchedSymbolicModel
    safe: Box
    target: Box
    avoid: tuple
    winning: np.ndarray
    value: np.ndarray
    allowed: np.ndarray
    iterations: int | None

    def __post_init__(self):
        self._delta = self.model.levels()
        self._search: dict = {}

    @property
    def n_winning(self) -> int:
        """Number of winning symbolic states :math:`(q, p, i)`."""
        return int(self.winning.sum())

    def _find(self, x, mode, i):
        _check_mode(self.model, mode, i)
        p, i = int(mode) - 1, int(i)
        if (p, i) not in self._search:
            self._search[(p, i)] = _Related(
                self.model, p, self.winning[:, p, i], self.value[:, p, i]
            )
        return self._search[(p, i)](x, self._delta[i])

    def witness(self, x, mode: int, i: int = 0) -> np.ndarray:
        """For each row of ``x`` in the concrete state ``(x, mode, i)``, a winning lattice
        index :math:`q` with :math:`V_p(x, q) \\le \\delta_i` and the smallest value
        (``-1``: none)."""
        return self._find(x, mode, i)[0]

    def entry_bound(self, x, mode: int, i: int = 0) -> np.ndarray:
        """:math:`\\tilde J` of each concrete state ``(x, mode, i)`` (``inf``: none)."""
        return self._find(x, mode, i)[1]

    def contains(self, x, mode: int, i: int = 0) -> np.ndarray:
        """Whether each row of ``x`` (with mode and counter) is related to a winning state."""
        _check_mode(self.model, mode, i)
        self._find(np.empty((0, self.model.points.shape[1])), mode, i)
        p, i = int(mode) - 1, int(i)
        return self._search[(p, i)].near(x, self._delta[i])

    def next_mode(self, x, mode: int, i: int) -> int:
        """The mode for the next period from ``(x, mode, i)``: an allowed mode of the
        minimising related state (the current one when allowed); ``0`` when none is related
        or that state is in the target (value 0)."""
        q = int(self.witness(np.asarray(x, float)[None], mode, i)[0])
        if q < 0:
            return 0
        ok = self.allowed[q, int(mode) - 1, int(i)]
        if not ok.any():
            return 0
        return int(mode) if ok[int(mode) - 1] else int(np.argmax(ok)) + 1

    @property
    def guarantee(self) -> Guarantee:
        """Reach-avoid from :meth:`contains` under :meth:`next_mode`, within
        :meth:`entry_bound` steps: `girard2012controller` Thm. 4.4 on the states
        :math:`(x, p, i)`; new and unproven as a whole (next-mode labels, see
        :meth:`DwellSafetyController.guarantee`; R-0044 page)."""
        return _reach_guarantee(
            self.model,
            "Thm. 4.2",
            "static refinement (4.2) of Girard 2012 Thm. 4.4 on (x, p, i) for the safe and "
            "target sets contracted by eps; one allowed mode of the minimising related state "
            "is a non-empty part of S_1 [elementary]" + _NEXT_MODE_LABELS,
            status="new_unproven",
        )


def switched_reach_controller(
    model: SwitchedSymbolicModel, safe: Box, target: Box, avoid: Sequence[Box] = ()
):
    """Reach-avoid controller: enter ``target`` while staying in ``safe`` (and in the
    certificate's region) and outside every box of ``avoid``, refined as in
    `girard2012controller` Thm. 4.4.

    The symbolic specification is the :math:`\\varepsilon`-contraction of the concrete one
    (Def. 3.4): safe lattice points are those whose :math:`\\varepsilon`-ball lies in ``safe``
    and misses ``avoid`` (as :func:`switched_safety_controller`), target points those whose
    ball also lies in ``target``. The least fixed point
    (:meth:`ddma.core.FiniteTransitions.reach_avoid`) gives each winning symbolic state its
    worst-case number of steps :math:`J_2` under the modes that lower it; the concrete
    controller uses a related state with the smallest :math:`J_2`. Returns a
    :class:`CommonReachController` (common function, no counters) or a
    :class:`DwellReachController`."""
    ask_carry_over("reach_avoid", model)
    ok = _safe_points(model, safe, avoid)
    tg = ok & _target_points(model, target)
    m, N = model.n_modes, model.dwell
    T = model.finite_transitions()
    if not model.records_mode:
        res = T.reach_avoid(tg, ~ok)
        return CommonReachController(
            model, safe, target, tuple(avoid), res.winning, res.value, res.allowed,
            res.iterations,
        )  # fmt: skip
    rep = m * N
    res = T.reach_avoid(np.repeat(tg, rep), ~np.repeat(ok, rep))
    n = len(ok)
    return DwellReachController(
        model, safe, target, tuple(avoid),
        res.winning.reshape(n, m, N), res.value.reshape(n, m, N),
        res.allowed.reshape(n, m, N, m), res.iterations,
    )  # fmt: skip
