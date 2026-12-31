"""Symbolic models of incrementally stable nonlinear control systems (Pola, Girard and
Tabuada 2008; Tabuada 2009, Sec. 11.4 and 11.6).

Catalogue #19 of ddma's abstraction plan (wave 3). A control system whose trajectories
forget their initial states (incremental stability) has a finite symbolic model on a lattice
of the state space that is approximately bisimilar to its sampled version: a lattice point
moves to the lattice point nearest to its successor, and the error made by rounding is
forgotten again by the contraction before it can pile up.

Notation (ddma notation table; source symbols in brackets)
-----------------------------------------------------------

- :math:`F(x, u)`: the step map (discrete time) or the flow :math:`\\xi_{x u}(\\tau)` over
  one sampling period :math:`\\tau` with a constant input (continuous time; the system
  :math:`S_\\tau(\\Sigma)` of `tabuada2009verification` Def. 11.4).
- :math:`V(x, x') = \\|x - x'\\|_P = \\sqrt{(x - x')^\\top P (x - x')}`: a quadratic
  incremental Lyapunov function, with :math:`\\underline\\alpha\\, r \\le V \\le
  \\overline\\alpha\\, r` for :math:`r = \\|x - x'\\Vert` (Euclidean:
  :math:`\\underline\\alpha = \\sqrt{\\lambda_{\\min}(P)}`, :math:`\\overline\\alpha =
  \\sqrt{\\lambda_{\\max}(P)}`; maximum norm: see :func:`_alphas`), and
  :math:`|V(x, x') - V(x, x'')| \\le \\gamma \\|x' - x''\\Vert` with
  :math:`\\gamma = \\overline\\alpha`.
- :math:`\\|\\cdot\\|`: the distance on states and inputs, the maximum norm by default as in
  `pola2008approximately` (``distance="inf"``), or the Euclidean norm of
  `tabuada2009verification` Ch. 10-11 (``distance="2"``); :math:`\\underline\\alpha,
  \\overline\\alpha, \\gamma` and the input gain are computed for it (for the maximum norm by
  :func:`_alphas`, ddma's elementary bounds).
- :math:`[\\mathbb R^n]_\\eta = \\{x : x_i = k_i h,\\ k_i \\in \\mathbb Z\\}` with
  :math:`h = 2\\eta` (maximum norm, `pola2008approximately` (4.3)) or :math:`h = 2\\eta / \\sqrt n`
  (Euclidean, `tabuada2009verification` Sec. 10.1): the lattice whose balls of radius
  :math:`\\eta` cover :math:`\\mathbb R^n`; its point nearest to any :math:`x` is within
  :math:`\\eta`.
- :math:`\\varepsilon`: precision; :math:`\\eta`: state quantisation; :math:`\\omega`: input
  quantisation; :math:`\\lambda`: decay rate (continuous time), :math:`c` contraction factor
  of :math:`F` (discrete time); :math:`\\sigma`: input gain.

The result (theory register R-0042)
-----------------------------------

`tabuada2009verification` Thm. 11.26 (the nonlinear form of Thm. 11.12 and 11.14; first
published as `pola2008approximately` Thm. 4.1 and 5.1): if :math:`V` decays along pairs of
trajectories, :math:`V(F(x, u), F(x', u')) \\le e^{-\\lambda\\tau} V(x, x') +
\\frac{\\sigma}{\\lambda}\\|u - u'\\Vert`, and

.. math:: \\eta \\le \\min\\Big\\{\\gamma^{-1}\\big(\\underline\\alpha\\varepsilon
   (1 - e^{-\\lambda\\tau}) - \\tfrac{\\sigma}{\\lambda}\\omega\\big),\\
   \\overline\\alpha^{-1}\\underline\\alpha\\varepsilon\\Big\\}
   \\qquad \\text{(11.32; (11.30) with } \\omega = 0)

then the relation

.. math:: R_\\varepsilon = \\{(x_{\\tau\\eta}, x_\\tau) : V(x_\\tau, x_{\\tau\\eta}) \\le
   \\underline\\alpha\\varepsilon\\}

is an :math:`\\varepsilon`-approximate alternating
simulation relation from the symbolic model to :math:`S_\\tau(\\Sigma)` (same input on both
sides), surjective, and an :math:`\\varepsilon`-approximate bisimulation relation when the
symbolic inputs are an :math:`\\omega`-lattice of constant inputs. The printed (11.30) has
:math:`1 - e^{\\lambda\\tau}`; the proof, (11.6) and (11.9) have :math:`1 - e^{-\\lambda\\tau}`
(minor misprint, literature errata).

What ddma computes, and what is its own [elementary] step
---------------------------------------------------------

- :func:`incremental_certificate`: :math:`P` from Jacobian bounds
  :math:`J_x \\in [\\underline J_x, \\overline J_x]`, :math:`J_u \\in [\\underline J_u,
  \\overline J_u]` (the same knowledge as Anas Makdesi's bounded-derivative methods, thesis
  Ch. 3). The matrix inequalities are affine in :math:`J_x`, so they hold on the whole
  interval matrix when they hold at its vertices; with the mean-value form
  :math:`F(x, u) - F(x', u') = \\bar J_x (x - x') + \\bar J_u (u - u')`
  (:math:`\\bar J` the averages of the Jacobian on the segment, inside the interval matrix
  when the segment lies where the bounds hold) this gives, in discrete time,
  :math:`\\|F(x, u) - F(x', u')\\|_P \\le c\\|x - x'\\|_P + s\\|u - u'\\Vert` with
  :math:`c = \\max_v \\|P^{1/2} J_v P^{-1/2}\\|_2`, :math:`s = \\max_v \\|P^{1/2} J_{u,v}\\|_2`
  (Euclidean input distance; for the maximum norm the largest
  :math:`\\|P^{1/2} J_{u,v} e\\|_2` over the unit cube's vertices :math:`e`),
  and in continuous time :math:`\\frac{d}{dt} V \\le -\\lambda V + \\sigma\\|u - u'\\Vert` with
  :math:`-\\lambda` the largest eigenvalue of :math:`\\frac12 P^{-1/2}(J_v^\\top P + P J_v)
  P^{-1/2}` over the vertices [elementary; theory register R-0042, "What ddma adds"].
- Discrete time with an additive disturbance :math:`w \\in [\\underline w, \\overline w]`
  (the symbolic model steps with the centre :math:`w_c`): the proof of Thm. 11.26 with
  :math:`e^{-\\lambda\\tau}` replaced by :math:`c`, :math:`\\frac{\\sigma}{\\lambda}\\omega` by
  :math:`s\\omega`, plus :math:`d = \\max_w \\|w - w_c\\|_P` [elementary].
- Bounds that hold only on a box (``region``) instead of :math:`\\mathbb R^n`: in discrete
  time the related pairs stay in :math:`B_\\varepsilon(q) \\subseteq` region when the
  symbolic states do, which the synthesis enforces [elementary]; in continuous time the
  trajectories over :math:`[0, \\tau]` must stay in the region too, which is an
  **uncertified** assumption here.
- The symbolic model keeps only the transition to the nearest lattice point (deterministic,
  as in `pola2008approximately` (4.4)); this is a sub-system of the book's
  :math:`S_{\\tau\\eta}`, and the proofs only use that each transition lands within
  :math:`\\eta` (continuous time: :math:`\\eta - \\rho` from a numerical flow with error
  :math:`\\rho`, `tabuada2009verification` Sec. 10.3).
- :func:`safety_controller`: the maximal safety controller of the symbolic model for the
  lattice points whose :math:`\\varepsilon`-ball lies in the safe box, refined to the
  concrete system through :math:`R_\\varepsilon` (static: any symbolic state related to
  :math:`x` gives the input) [elementary, from the alternating simulation].
- Reach-avoid, generalized Büchi and automaton goals: :func:`ddma.core.tracking_controller`
  on :meth:`SymbolicModel.relation` (witness: the balls, interface: ``inputs``), a
  controller that tracks a related lattice point (theory register R-0057, R-0058;
  ``new_unproven``).

Status: ``published`` only in the source's setting (continuous time, bounds on all of
:math:`\\mathbb R^n`, one vertex, i.e. an affine system: Thm. 11.12 / 11.14 literally, no
disturbance, input Jacobian a single matrix, Euclidean norm ``distance="2"``); the maximum
norm uses ddma's constants (:func:`_alphas`) and is ``new_unproven``; everything else rests
on the [elementary] steps above and is ``new_unproven``. The safety controller is always
``new_unproven``: its static refinement is ddma's step (the source refines by feedback
composition, Sec. 11.3).
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..core import Box, Citation, Guarantee
from ..core.certificate.decrease import Decrease
from ..core.finite_model.finite import DeterministicTransitions
from ..core.guarantee.guarantees import Assumption, RelationHolds, SpecificationSatisfied
from ..core.relation.goals import ask_carry_over
from ..core.relation.relations import BallWitness, Distance, InputPoints, Precision, Relation

__all__ = [
    "IncrementalCertificate",
    "incremental_certificate",
    "interval_vertices",
    "SymbolicModel",
    "build_symbolic_model",
    "SafetyController",
    "safety_controller",
]

PGT08 = "pola2008approximately"
TABUADA = "tabuada2009verification"
TOL = 1e-9
MAX_VERTICES = 4096


def _sym(X) -> np.ndarray:
    X = np.asarray(X, float)
    return (X + X.T) / 2


def interval_vertices(lo, hi, max_vertices: int = MAX_VERTICES) -> np.ndarray:
    """The vertices of the interval matrix :math:`[lo, hi]` (entries with
    :math:`lo = hi` are kept fixed), shape ``(k, n, m)``. Raises ``ValueError`` above
    ``max_vertices``."""
    lo = np.atleast_2d(np.asarray(lo, float))
    hi = np.atleast_2d(np.asarray(hi, float))
    if lo.shape != hi.shape or np.any(lo > hi):
        raise ValueError("the bounds must have one shape and lo <= hi")
    free = np.argwhere(hi > lo)
    if 2 ** len(free) > max_vertices:
        raise ValueError(
            f"{len(free)} uncertain entries give 2^{len(free)} vertices (max {max_vertices})"
        )
    out = np.repeat(lo[None], 2 ** len(free), axis=0)
    for k, bits in enumerate(itertools.product((0, 1), repeat=len(free))):
        for (i, j), b in zip(free, bits):
            if b:
                out[k, i, j] = hi[i, j]
    return out


def _sqrtm(P):
    w, V = np.linalg.eigh(_sym(P))
    if w[0] <= 0:
        raise ValueError("P must be positive definite")
    return (V * np.sqrt(w)) @ V.T, (V / np.sqrt(w)) @ V.T, w


def _rates(P, Vx, time):
    """The best rate for this P over the vertices, by eigenvalues: discrete time the
    contraction factor c, continuous time the decay rate lambda (may be <= 0)."""
    L, Li, _ = _sqrtm(P)
    if time == "discrete":
        return max(np.linalg.norm(L @ J @ Li, 2) for J in Vx)
    return -max(np.linalg.eigvalsh(_sym(Li @ (J.T @ P + P @ J) @ Li) / 2)[-1] for J in Vx)


DISTANCES = ("inf", "2")
MAX_CUBE_DIM = 16


def _cube_vertices(n):
    return np.array(list(itertools.product((-1.0, 1.0), repeat=n)))


def _check_distance(distance):
    if distance not in DISTANCES:
        raise ValueError(f"distance must be one of {DISTANCES}, not {distance!r}")


def _alphas(P, distance):
    """:math:`(\\underline\\alpha, \\overline\\alpha)` with
    :math:`\\underline\\alpha\\|e\\| \\le \\|e\\|_P \\le \\overline\\alpha\\|e\\|` in the state
    distance. Euclidean: :math:`\\sqrt{\\lambda_{\\min}(P)}` and
    :math:`\\sqrt{\\lambda_{\\max}(P)}`. Maximum norm: :math:`\\min_i (P^{-1})_{ii}^{-1/2}`
    (the least :math:`\\|e\\|_P` on the hyperplane :math:`e_i = 1`, at most the least on the
    face :math:`e_i = 1, |e_j| \\le 1` of the unit cube) and the largest :math:`\\|v\\|_P`
    over the cube's vertices (a convex function's maximum on the cube; above 16 dimensions
    the bound :math:`\\sqrt{n\\lambda_{\\max}(P)}`) [elementary]."""
    w = np.linalg.eigvalsh(_sym(P))
    if distance == "2":
        return float(np.sqrt(w[0])), float(np.sqrt(w[-1]))
    n = P.shape[0]
    lo = float(np.min(1.0 / np.sqrt(np.diag(np.linalg.inv(_sym(P))))))
    if n <= MAX_CUBE_DIM:
        V = _cube_vertices(n)
        hi = float(np.sqrt(np.max(np.einsum("ij,jk,ik->i", V, P, V))))
    else:
        hi = float(np.sqrt(n * w[-1]))
    return lo, hi


def _gain(P, Vu, distance):
    """Input gain :math:`s = \\max_v \\max_{\\|e\\| \\le 1} \\|P^{1/2} J_{u,v} e\\|_2`, the input
    distance :math:`\\|e\\|` Euclidean (spectral norm) or the maximum norm (largest over the
    cube's vertices; above 16 inputs :math:`\\sqrt m` times the spectral norm) [elementary]."""
    if Vu is None or Vu.shape[2] == 0:
        return 0.0
    L, _, _ = _sqrtm(P)
    if distance == "2":
        return max(np.linalg.norm(L @ J, 2) for J in Vu)
    m = Vu.shape[2]
    if m > MAX_CUBE_DIM:
        return float(np.sqrt(m)) * max(np.linalg.norm(L @ J, 2) for J in Vu)
    E = _cube_vertices(m)
    return max(float(np.max(np.linalg.norm(E @ (L @ J).T, axis=1))) for J in Vu)


@dataclass(frozen=True, eq=False)
class IncrementalCertificate:
    """A checked quadratic incremental Lyapunov function :math:`V(x, x') = \\|x - x'\\|_P`
    (:func:`incremental_certificate`).

    - ``P``: positive definite matrix;
    - ``time``: ``"discrete"`` (``rate`` is the contraction factor :math:`c < 1` of the step
      map) or ``"continuous"`` (``rate`` is the decay rate :math:`\\lambda > 0`);
    - ``input_gain``: :math:`s` (discrete) or :math:`\\sigma` (continuous), see the module;
    - ``region``: the box where the Jacobian bounds hold (``None``: all of
      :math:`\\mathbb R^n`);
    - ``n_vertices``: number of vertices of the state Jacobian bounds checked;
    - ``n_input_vertices``: number of vertices of the input Jacobian bounds (0: none given,
      the input gain is then unknown and only the alternating simulation with shared inputs
      is available);
    - ``method``: ``"sdp"`` or ``"given"``; ``info``: solver details;
    - ``distance``: the distance on states and inputs in which the precision, the
      quantisations and :math:`\\underline\\alpha, \\overline\\alpha, \\gamma, s` are read:
      ``"inf"`` (maximum norm, as in `pola2008approximately`; default) or ``"2"``
      (Euclidean, as in `tabuada2009verification` Ch. 10-11).

    ``rate`` and ``input_gain`` are recomputed from ``P`` by eigenvalues and singular values
    at every vertex (the maximum-norm input gain over the unit cube's vertices too), whatever
    produced ``P``.
    """

    P: np.ndarray
    time: str
    rate: float
    input_gain: float
    region: Box | None
    n_vertices: int
    method: str
    info: dict = field(default_factory=dict)
    n_input_vertices: int = 0
    distance: str = "inf"

    def __post_init__(self):
        _check_distance(self.distance)

    @property
    def alpha_lo(self) -> float:
        """:math:`\\underline\\alpha`, a constant with :math:`\\underline\\alpha\\|e\\| \\le
        \\|e\\|_P` in the state distance (the largest one for the Euclidean norm):
        :math:`\\sqrt{\\lambda_{\\min}(P)}` (Euclidean), :math:`\\min_i (P^{-1})_{ii}^{-1/2}`
        (maximum norm, a valid but possibly conservative constant) [elementary]."""
        return _alphas(self.P, self.distance)[0]

    @property
    def alpha_hi(self) -> float:
        """:math:`\\overline\\alpha`, with :math:`\\|e\\|_P \\le \\overline\\alpha\\|e\\|`:
        :math:`\\sqrt{\\lambda_{\\max}(P)}` (Euclidean), the largest :math:`\\|v\\|_P` over
        the unit cube's vertices (maximum norm) [elementary]; also :math:`\\gamma`."""
        return _alphas(self.P, self.distance)[1]

    @property
    def gamma(self) -> float:
        """:math:`\\gamma`: :math:`|V(x, x') - V(x, x'')| \\le \\gamma\\|x' - x''\\Vert`
        (triangle inequality in the :math:`P`-norm, then :math:`\\overline\\alpha`)."""
        return self.alpha_hi

    def decrease(self) -> Decrease:
        """The inequality :math:`V^+ \\le c V + s\\omega` (discrete time) or :math:`\\dot V \\le
        -\\lambda V + \\sigma\\omega` for two runs whose inputs differ by at most
        :math:`\\omega`, as the record shared by all certificate functions
        (:class:`ddma.core.Decrease`, R-0295)."""
        if not self.n_input_vertices:
            raise ValueError("no bounds of the input Jacobian were given: the gain is unknown")
        time = "steps" if self.time == "discrete" else "continuous"
        return Decrease(self.rate, gain=self.input_gain, time=time)

    def norm(self, e) -> np.ndarray:
        """:math:`\\|e\\|_P` of each row of ``e``."""
        E = np.atleast_2d(np.asarray(e, float))
        v = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", E, self.P, E), 0.0))
        return v[0] if np.ndim(e) == 1 else v

    def step_factor(self, tau: float | None = None) -> float:
        """Contraction of :math:`V` over one step: :math:`c` or :math:`e^{-\\lambda\\tau}`."""
        if self.time == "discrete":
            return float(self.rate)
        if tau is None or tau <= 0:
            raise ValueError("continuous time needs the sampling time tau > 0")
        return float(np.exp(-self.rate * tau))

    def input_term(self, omega: float, tau: float | None = None) -> float:
        """Input term of one step: :math:`s\\omega` (discrete) or
        :math:`\\frac{\\sigma}{\\lambda}\\omega` (continuous, as in the proof of
        `tabuada2009verification` Thm. 11.26)."""
        if omega == 0:
            return 0.0
        if self.time == "discrete":
            return float(self.input_gain * omega)
        return float(self.input_gain * omega / self.rate)

    def max_eta(
        self, eps: float, tau: float | None = None, omega: float = 0.0, disturbance: float = 0.0
    ) -> float:
        """The largest :math:`\\eta` of (11.32) (`tabuada2009verification` Thm. 11.26; with
        ``disturbance`` :math:`d` and discrete time, the [elementary] analogue):
        :math:`\\min\\{(\\underline\\alpha\\varepsilon(1 - f) - \\text{input} - d) / \\gamma,\\
        \\underline\\alpha\\varepsilon / \\overline\\alpha\\}` with :math:`f` the
        :meth:`step_factor`. Non-positive: no quantisation works."""
        f = self.step_factor(tau)
        a, A = self.alpha_lo, self.alpha_hi
        first = (a * eps * (1 - f) - self.input_term(omega, tau) - disturbance) / self.gamma
        return float(min(first, a * eps / A))

    def min_epsilon(
        self, eta: float, tau: float | None = None, omega: float = 0.0, disturbance: float = 0.0
    ) -> float:
        """The smallest :math:`\\varepsilon` with ``max_eta(eps) >= eta`` (both conditions of
        (11.32) solved for :math:`\\varepsilon`)."""
        f = self.step_factor(tau)
        a, A = self.alpha_lo, self.alpha_hi
        e1 = (self.gamma * eta + self.input_term(omega, tau) + disturbance) / (a * (1 - f))
        return float(max(e1, A * eta / a))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "incremental_certificate",
            "P": self.P.tolist(),
            "time": self.time,
            "rate": float(self.rate),
            "input_gain": float(self.input_gain),
            "region": None
            if self.region is None
            else [self.region.lo.tolist(), self.region.hi.tolist()],
            "n_vertices": int(self.n_vertices),
            "method": self.method,
            "distance": self.distance,
        }


def _feasible(Vx, rate, time, cp, solver, cond=None):
    n = Vx.shape[1]
    P = cp.Variable((n, n), symmetric=True)
    t = cp.Variable()
    cons = [P >> np.eye(n)]
    for J in Vx:
        if time == "discrete":
            cons.append(cp.bmat([[rate**2 * P, J.T @ P], [P @ J, P]]) >> 0)
        else:
            cons.append(J.T @ P + P @ J + 2 * rate * P << 0)
    if cond:
        cons.append(P << t * np.eye(n))
        prob = cp.Problem(cp.Minimize(t), cons)
    else:
        prob = cp.Problem(cp.Minimize(0), cons)
    try:
        with warnings.catch_warnings():  # inaccurate solutions are re-checked by eigenvalues
            warnings.simplefilter("ignore")
            prob.solve(solver=solver)
    except Exception:
        return None
    if prob.status in ("optimal", "optimal_inaccurate") and P.value is not None:
        return _sym(P.value)
    return None


def incremental_certificate(
    Jx_lo,
    Jx_hi,
    Ju_lo=None,
    Ju_hi=None,
    *,
    time: str = "discrete",
    P=None,
    region: Box | None = None,
    tau: float | None = None,
    n_rates: int = 8,
    solver: str | None = None,
    max_vertices: int = MAX_VERTICES,
    objective: Callable | None = None,
    distance: str = "inf",
) -> IncrementalCertificate:
    """A quadratic incremental Lyapunov function from Jacobian bounds (see the module).

    ``distance``: ``"inf"`` (maximum norm on states and inputs, as in
    `pola2008approximately`; default) or ``"2"`` (Euclidean, as in
    `tabuada2009verification` Ch. 10-11); it sets :math:`\\underline\\alpha`,
    :math:`\\overline\\alpha`, :math:`\\gamma` and :math:`s` and the choice of :math:`P` below.

    ``Jx_lo``, ``Jx_hi`` (n, n): bounds on :math:`\\partial F / \\partial x` (discrete time:
    of the step map; continuous time: of the vector field) on ``region`` (``None``: on all of
    :math:`\\mathbb R^n`); ``Ju_lo``, ``Ju_hi`` (n, m): bounds on the input Jacobian (for the
    input gain; ``None``: gain 0, enough for the alternating simulation, where both systems
    use the same input).

    ``P`` given: checked only (``method="given"``). Otherwise (CVXPY, ``pip install
    ddma[sdp]``): bisection for the best rate over :math:`P \\succeq I`, then for ``n_rates``
    rates between it and 1 (discrete) or 0 (continuous) the :math:`P` of smallest condition
    number; kept: the one with the largest quantisation per precision,
    :math:`(1 - f)\\underline\\alpha / \\overline\\alpha` (:math:`f` = :meth:`step_factor`
    at ``tau``; continuous time without ``tau``: :math:`\\lambda\\underline\\alpha /
    \\overline\\alpha`), or the largest ``objective(certificate)`` when given (e.g. minus
    :meth:`IncrementalCertificate.min_epsilon` for a given quantisation and disturbance).
    Rate and gain are recomputed from the kept :math:`P` by
    eigenvalues. ``ValueError`` when no :math:`P` is found (not incrementally stable in any
    quadratic metric over these bounds)."""
    if time not in ("discrete", "continuous"):
        raise ValueError("time must be 'discrete' or 'continuous'")
    _check_distance(distance)
    Vx = interval_vertices(Jx_lo, Jx_hi, max_vertices)
    n = Vx.shape[1]
    if Vx.shape[2] != n:
        raise ValueError("the state Jacobian bounds must be square")
    Vu = None
    if Ju_lo is not None:
        Vu = interval_vertices(Ju_lo, Ju_hi, max_vertices)
        if Vu.shape[1] != n:
            raise ValueError("the input Jacobian bounds must have n rows")
    if P is not None:
        P = _sym(P)
        method, info = "given", {}
    else:
        try:
            import cvxpy as cp
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise ImportError("searching P needs CVXPY: pip install ddma[sdp]") from exc
        solver = solver or next(
            (s for s in ("CLARABEL", "SCS") if s in cp.installed_solvers()), None
        )
        if time == "discrete":
            lo = max(max(abs(np.linalg.eigvals(J))) for J in Vx)  # spectral radius bound
            hi = 1.0
            if lo >= 1 or _feasible(Vx, 1 - 1e-9, time, cp, solver) is None:
                raise ValueError(
                    "no quadratic metric in which the step map contracts on these bounds"
                )
            for _ in range(30):
                mid = (lo + hi) / 2
                if _feasible(Vx, mid, time, cp, solver) is None:
                    lo = mid
                else:
                    hi = mid
            best = hi
            rates = best + (1 - best) * np.linspace(0.0, 0.9, n_rates) ** 1.5
        else:
            lo = 0.0
            hi = min(-max(np.linalg.eigvals(J).real) for J in Vx)
            if hi <= 0 or _feasible(Vx, 1e-9 * max(1, hi), time, cp, solver) is None:
                raise ValueError("no quadratic metric in which the flow contracts on these bounds")
            for _ in range(30):
                mid = (lo + hi) / 2
                if _feasible(Vx, mid, time, cp, solver) is None:
                    hi = mid
                else:
                    lo = mid
            best = lo
            rates = best * (1 - np.linspace(0.0, 0.9, n_rates) ** 1.5)
        cands = []
        for r in rates:
            Pr = _feasible(Vx, float(r), time, cp, solver, cond=True)
            if Pr is not None:
                cands.append(Pr)
        if not cands:
            raise ValueError("the SDP found no metric")

        def score(Pc):
            rate = _rates(Pc, Vx, time)
            a, A = _alphas(Pc, distance)
            if time == "discrete":
                f = rate
            elif tau is not None:
                f = np.exp(-rate * tau)
            else:
                return rate * a / A
            return (1 - f) * a / A

        if objective is not None:

            def score(Pc):  # noqa: F811 - the caller's objective on a checked candidate
                return objective(
                    IncrementalCertificate(
                        Pc, time, float(_rates(Pc, Vx, time)), float(_gain(Pc, Vu, distance)),
                        region, len(Vx), "sdp", {}, 0 if Vu is None else len(Vu), distance,
                    )
                )  # fmt: skip

        P = max(cands, key=score)
        method, info = "sdp", {"solver": solver, "best_rate": float(best), "n_tried": len(cands)}
    rate = float(_rates(P, Vx, time))
    if time == "discrete" and not rate < 1:
        raise ValueError(f"P does not certify contraction: factor {rate:.6g} >= 1")
    if time == "continuous" and not rate > 0:
        raise ValueError(f"P does not certify contraction: rate {rate:.6g} <= 0")
    return IncrementalCertificate(
        P, time, rate, float(_gain(P, Vu, distance)), region, len(Vx), method, info,
        0 if Vu is None else len(Vu), distance,
    )  # fmt: skip


def _in_norm(c) -> str:
    return " (maximum norm)" if c.distance == "inf" else " (Euclidean norm)"


def _lattice_h(eta_l, n, distance):
    """Spacing of the cubic lattice whose nearest point is within :math:`\\eta` of any
    point: :math:`2\\eta / \\sqrt n` (Euclidean, `tabuada2009verification` Sec. 10.1),
    :math:`2\\eta` (maximum norm, `pola2008approximately` (4.3))."""
    return 2.0 * eta_l if distance == "inf" else 2.0 * eta_l / np.sqrt(n)


@dataclass(eq=False)
class SymbolicModel:
    """The finite symbolic model on the lattice (:func:`build_symbolic_model`).

    ``points`` (N, n): lattice points in ``domain``; ``inputs`` (k, m); ``successor``
    (N, k): index of the nearest lattice point to the nominal successor, ``-1`` when it
    leaves the domain; ``spacing``: lattice step :math:`h`; ``eps``, ``eta``, ``tau``,
    ``omega``, ``disturbance`` (:math:`d`), ``flow_error`` (:math:`\\rho`): the parameters
    of the relation; ``certificate``."""

    points: np.ndarray
    inputs: np.ndarray
    successor: np.ndarray
    spacing: float
    origin_index: np.ndarray
    shape: tuple
    domain: Box
    eps: float
    eta: float
    certificate: IncrementalCertificate
    tau: float | None = None
    omega: float = 0.0
    disturbance: float = 0.0
    flow_error: float = 0.0
    w_center: np.ndarray | None = None
    flow_error_certified: bool = False

    def finite_transitions(self, successor_sets: str = "union") -> DeterministicTransitions:
        """The model as the shared finite contract (:class:`ddma.core.FiniteTransitions`):
        states are the lattice points, inputs the input points, one successor per pair
        (``-1``: leaves the domain, disabled). Every synthesis function of ddma
        (:func:`ddma.safety`, :func:`ddma.reach_avoid`, :func:`ddma.generalized_buchi`,
        :func:`ddma.synthesis.omega.product_game` with labels the caller gives) accepts the
        model through it, at the symbolic level (the returned :class:`ddma.Controller` has no
        concrete-state methods for a lattice model).
        ``successor_sets`` is accepted for the contract's interface and has no effect."""
        return DeterministicTransitions(self.successor)

    @property
    def n_states(self) -> int:
        """Number of lattice points (symbolic states)."""
        return len(self.points)

    @property
    def n_inputs(self) -> int:
        """Number of symbolic inputs."""
        return len(self.inputs)

    def index_of(self, x) -> np.ndarray:
        """Flat index of the lattice point nearest to each row of ``x`` (``-1`` outside the
        domain's lattice)."""
        x = np.atleast_2d(np.asarray(x, float))
        k = np.rint(x / self.spacing).astype(np.int64) - self.origin_index
        ok = np.all((k >= 0) & (k < np.array(self.shape)), axis=1)
        out = np.full(len(x), -1, dtype=np.int64)
        if ok.any():
            out[ok] = np.ravel_multi_index(tuple(k[ok].T), self.shape)
        return out

    def is_published(self) -> bool:
        """Whether the guarantee rests on the source alone (see the module's Status)."""
        c = self.certificate
        return (
            c.time == "continuous"
            and c.region is None
            and c.n_vertices == 1
            and c.n_input_vertices <= 1
            and self.disturbance == 0
            and self.flow_error_certified
            and c.distance == "2"
        )

    def as_abstraction(self, system):
        """The record view: a :class:`ddma.core.Abstraction` from the concrete discrete-time
        system ``system`` (the sampled system in continuous time) to this model as a
        :class:`ddma.core.FiniteTransitionSystem` whose states output their lattice points,
        with :meth:`relation` (symbolic input ``p`` answered by ``inputs[p]``) and
        :attr:`guarantee` (R-0042). See :func:`ddma.core.guarantee._views.lattice_as_abstraction`.
        Nothing is recomputed."""
        from ..core.guarantee._views import lattice_as_abstraction

        return lattice_as_abstraction(
            self, system, points=self.points, inputs=self.inputs,
            name="ddma.incremental_stability",
            parameters={"eps": float(self.eps), "eta": float(self.eta),
                        "n_points": int(self.n_states), "n_inputs": int(self.n_inputs)},
        )  # fmt: skip

    def relation(self) -> Relation:
        """:math:`R_\\varepsilon` as a core :class:`~ddma.core.Relation`: an
        :math:`\\varepsilon`-approximate alternating simulation, symbolic model on the left,
        output (state) distance the certificate's (maximum norm by default, Euclidean with
        ``distance="2"``); two-sided (a bisimulation) only when there is no
        disturbance, ``omega`` is set (constant inputs on an :math:`\\omega`-lattice of the
        input set, which the caller must ensure), the input gain is known and no transition
        leaves the domain. The witness is the ball
        :math:`V(x, q) = \\|x - q\\|_P \\le \\underline\\alpha\\varepsilon` around each lattice
        point (:class:`~ddma.core.BallWitness`) and the interface answers symbolic input ``p`` by
        ``inputs[p]`` (:class:`~ddma.core.InputPoints`), as the model is built (F-67)."""
        c = self.certificate
        return Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm=c.distance),
            precision=Precision(float(self.eps)),
            witness=BallWitness(self.points, c.alpha_lo * self.eps, P=c.P),
            interface=InputPoints(self.inputs),
            two_sided=bool(
                self.omega > 0
                and self.disturbance == 0
                and self.certificate.n_input_vertices > 0
                and np.all(self.successor >= 0)
            ),
        )

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of :meth:`relation` (R-0042)."""
        c = self.certificate
        assumptions = [
            Assumption(
                "jacobian_bounds",
                "the Jacobian of "
                + ("the step map" if c.time == "discrete" else "the vector field")
                + " lies in the given interval matrices "
                + ("on all of R^n" if c.region is None else "on the region box"),
                certified=False,
            ),
            Assumption(
                "certificate",
                f"V = ||x - x'||_P with {'contraction factor' if c.time == 'discrete' else 'rate'}"
                f" {c.rate:.6g} and input gain {c.input_gain:.6g} at all {c.n_vertices} "
                "vertices (eigenvalues / singular values"
                + ("; input gain over the unit cube's vertices)" if c.distance == "inf" else ")"),
                parameters={"method": c.method},
            ),
            Assumption(
                "quantisation",
                f"eta = {self.eta:.6g} <= max_eta(eps = {self.eps:.6g}) "
                f"= {c.max_eta(self.eps, self.tau, self.omega, self.disturbance):.6g}",
            ),
            Assumption(
                "rounding",
                "floating-point rounding of the checks is not certified",
                certified=False,
            ),  # fmt: skip
        ]
        if c.region is not None and c.time == "discrete":
            assumptions.append(
                Assumption(
                    "region",
                    "the relation is claimed only for pairs (q, x) whose ball B_eps(q) lies in "
                    "the region of the Jacobian bounds (the safety synthesis enforces it)",
                )
            )
        if self.omega > 0:
            assumptions.append(
                Assumption(
                    "input_lattice",
                    f"the symbolic inputs cover the input set within omega = {self.omega:g}"
                    + _in_norm(c),
                    certified=False,
                )
            )
        if c.time == "continuous":
            assumptions.append(
                Assumption(
                    "flow_error",
                    f"the numerical flow is within rho = {self.flow_error:.3g}{_in_norm(c)} of "
                    "the true flow at tau",
                    certified=self.flow_error_certified,
                )
            )
            if c.region is not None:
                assumptions.append(
                    Assumption(
                        "region",
                        "related trajectories stay in the region over each sampling period",
                        certified=False,
                    )
                )
        if self.disturbance:
            assumptions.append(
                Assumption(
                    "disturbance",
                    f"additive disturbance w with ||w - w_c||_P <= d = {self.disturbance:.6g}",
                    certified=False,
                )
            )
        published = self.is_published()
        note = (
            "symbolic model of an incrementally stable system (Pola-Girard-Tabuada 2008; "
            "Tabuada 2009 Thm. 11.12/11.14/11.26)"
        )
        if not published:
            note += (
                "; rests on ddma's [elementary] steps (vertex certificate, discrete-time "
                "analogue, disturbance term, region; R-0042 page)"
            )
        return Guarantee(
            RelationHolds(self.relation()),
            assumptions=tuple(assumptions),
            sources=(
                Citation(TABUADA, "Def. 11.11, 11.13, Thm. 11.12, 11.14, 11.26"),
                Citation(PGT08, "Thm. 4.1, 5.1, (4.4)"),
            ),
            results=("R-0042",),
            status=None if published else "new_unproven",
            note=note,
        )


def build_symbolic_model(
    step: Callable,
    certificate: IncrementalCertificate,
    inputs,
    domain: Box,
    *,
    eps: float | None = None,
    eta: float | None = None,
    tau: float | None = None,
    omega: float = 0.0,
    disturbance: Box | None = None,
    flow_error: float = 0.0,
    flow_error_certified: bool = False,
    max_states: int = 2_000_000,
) -> SymbolicModel:
    """The symbolic model on the lattice of ``domain`` (see the module).

    ``step(X, u) -> X+``: the nominal step map (discrete time) or the numerical flow over
    ``tau`` (continuous time), rows of ``X``, one input ``u``. ``inputs`` (k, m): the
    symbolic inputs; ``omega``: their quantisation when they are an :math:`\\omega`-lattice of
    the input set (only the bisimulation needs it). ``disturbance``: box of an additive
    disturbance of the step (discrete time; the model steps with its centre). Give ``eps``
    (then :math:`\\eta` = the largest allowed) or ``eta`` (then :math:`\\varepsilon` = the
    smallest allowed), or both (checked). ``flow_error`` :math:`\\rho`: the lattice uses
    :math:`\\eta - \\rho` (`tabuada2009verification` Sec. 10.3)."""
    c = certificate
    dom = domain
    n = len(dom.lo)
    if c.P.shape[0] != n:
        raise ValueError("the certificate and the domain have different dimensions")
    if c.time == "discrete" and tau is not None:
        tau = None
    if omega > 0 and c.n_input_vertices == 0:
        raise ValueError("omega > 0 needs a certificate built with input Jacobian bounds")
    d, w_c = 0.0, None
    if disturbance is not None:
        if c.time != "discrete":
            raise ValueError("disturbances are supported in discrete time only")
        w_c = (np.asarray(disturbance.lo, float) + np.asarray(disturbance.hi, float)) / 2
        r = (np.asarray(disturbance.hi, float) - np.asarray(disturbance.lo, float)) / 2
        V = interval_vertices(-r[:, None], r[:, None])[:, :, 0]
        d = float(np.max(c.norm(V))) if len(V) else 0.0
    if eps is None and eta is None:
        raise ValueError("give eps or eta")
    if eta is None:
        eta = c.max_eta(eps, tau, omega, d)
        if eta <= 0:
            raise ValueError(f"no quantisation achieves eps = {eps:g} (max_eta {eta:.3g})")
    elif eps is None:
        eps = c.min_epsilon(eta, tau, omega, d)
    if eta > c.max_eta(eps, tau, omega, d) * (1 + 1e-12):
        raise ValueError(f"eta = {eta:g} is above max_eta(eps) = {c.max_eta(eps, tau, omega, d):g}")
    eta_l = eta - flow_error
    if eta_l <= 0:
        raise ValueError("flow_error must be below eta")
    h = _lattice_h(eta_l, n, c.distance)
    k_lo = np.ceil(np.asarray(dom.lo, float) / h - 1e-12).astype(np.int64)
    k_hi = np.floor(np.asarray(dom.hi, float) / h + 1e-12).astype(np.int64)
    shape = tuple(int(v) for v in np.maximum(k_hi - k_lo + 1, 0))
    N = int(np.prod(shape))
    if N == 0:
        raise ValueError("no lattice point in the domain")
    if N > max_states:
        raise ValueError(f"{N} lattice points (max {max_states}); raise eta or eps")
    idx = np.array(np.unravel_index(np.arange(N), shape)).T + k_lo
    points = idx * h
    inputs = np.atleast_2d(np.asarray(inputs, float))
    model = SymbolicModel(
        points, inputs, np.empty((N, len(inputs)), np.int64), h, k_lo, shape, dom,
        float(eps), float(eta), c, tau, float(omega), d, float(flow_error), w_c,
        bool(flow_error_certified),
    )  # fmt: skip
    for j, u in enumerate(inputs):
        nxt = np.asarray(step(points, u), float).reshape(N, n)
        if w_c is not None:
            nxt = nxt + w_c
        model.successor[:, j] = model.index_of(nxt)
    return model


@dataclass(eq=False)
class SafetyController:
    """The maximal safety controller of a :class:`SymbolicModel`, refined to the concrete
    system (:func:`safety_controller`).

    ``winning`` (N,): symbolic winning states; ``allowed`` (N, k): inputs that keep a
    winning state winning. :meth:`contains` is the related set
    :math:`\\{x : \\exists q \\text{ winning}, V(x, q) \\le \\underline\\alpha\\varepsilon\\}`
    (exact search over the lattice points near :math:`x`, after a fast precomputed cover);
    :meth:`safe_input` gives an allowed input of the witness :math:`q`. The set is
    invariant under the refined controller for every disturbance in the model's box."""

    model: SymbolicModel
    safe: Box
    winning: np.ndarray
    allowed: np.ndarray
    iterations: int
    max_offsets: int = 2_000_000

    def __post_init__(self):
        m, c = self.model, self.model.certificate
        self._first = np.where(self.allowed.any(1), self.allowed.argmax(1), -1)
        if np.any(self.winning & (self._first < 0)):  # pragma: no cover - fixed point
            raise RuntimeError("a winning state without an allowed input")
        # offsets o (from the nearest lattice point k of x) that can hold a witness:
        # ||x - (k + o) h||_P <= alpha_lo eps and ||x - k h|| <= eta_l give
        # ||o h||_P <= alpha_lo eps + alpha_hi eta_l, so |o_i h| <= that times sqrt((P^-1)_ii)
        eta_l = m.eta - m.flow_error
        R = c.alpha_lo * m.eps + c.alpha_hi * eta_l
        Pinv = np.linalg.inv(c.P)
        half = np.floor(R * np.sqrt(np.diag(Pinv)) / m.spacing).astype(int)
        half = np.minimum(half, np.array(m.shape))
        if np.prod(2 * half + 1) > self.max_offsets:
            raise ValueError(
                f"{int(np.prod(2 * half + 1))} candidate offsets per point (max "
                f"{self.max_offsets}): eps is too large for the lattice spacing"
            )
        grids = np.meshgrid(*[np.arange(-k, k + 1) for k in half], indexing="ij")
        offs = np.stack([g.ravel() for g in grids], axis=1)
        offs = offs[c.norm(offs * m.spacing) <= R * (1 + 1e-12)]
        order = np.argsort(c.norm(offs * m.spacing), kind="stable")
        self._offsets = offs[order]
        self._cover = self._dilate()
        self._maybe = self._near()

    def _near(self) -> np.ndarray:
        """For each lattice point k, whether some winning q lies within the candidate radius
        (a necessary condition for a witness of any x whose nearest point is k)."""
        m = self.model
        W = self.winning.reshape(m.shape)
        out = np.zeros(m.shape, bool)
        for o in self._offsets:
            if np.any(np.abs(o) >= np.array(m.shape)):
                continue
            src = tuple(slice(max(0, -oi), s - max(0, oi)) for oi, s in zip(o, m.shape))
            dst = tuple(slice(max(0, oi), s - max(0, -oi)) for oi, s in zip(o, m.shape))
            out[dst] |= W[src]
        return out.reshape(-1)

    def _dilate(self) -> np.ndarray:
        """For each lattice point k, a winning q with
        :math:`\\|k - q\\|_P \\le \\underline\\alpha\\varepsilon - \\overline\\alpha(\\eta - \\rho)`
        (``-1``: none): every x whose nearest lattice point is k is then related to q (a fast
        sufficient test; :meth:`contains` searches exactly where it fails)."""
        m, c = self.model, self.model.certificate
        rad = c.alpha_lo * m.eps - c.alpha_hi * (m.eta - m.flow_error)
        cover = np.full(m.n_states, -1, np.int64)
        if rad <= 0 or not self.winning.any():
            return cover
        offs = self._offsets[c.norm(self._offsets * m.spacing) <= rad][::-1]
        W = self.winning.reshape(m.shape)
        C = cover.reshape(m.shape)
        flat = np.arange(m.n_states).reshape(m.shape)
        for o in offs:  # farthest first, so the nearest witness is written last
            if np.any(np.abs(o) >= np.array(m.shape)):
                continue
            src = tuple(slice(max(0, -oi), s - max(0, oi)) for oi, s in zip(o, m.shape))
            dst = tuple(slice(max(0, oi), s - max(0, -oi)) for oi, s in zip(o, m.shape))
            w = W[src]  # cover[k] = q for k = q + o, q winning
            C[dst][w] = flat[src][w]
        return C.reshape(-1)

    def _witness(self, x):
        m, c = self.model, self.model.certificate
        x = np.atleast_2d(np.asarray(x, float))
        k0 = np.rint(x / m.spacing).astype(np.int64)
        q0 = m.index_of(x)
        out = np.full(len(x), -1, np.int64)
        ok = q0 >= 0
        out[ok] = self._cover[q0[ok]]
        # exact search only where a witness may exist (points outside the lattice's domain
        # can still be related to a point near its edge)
        # a witness q has ||x - q|| <= eps and B_eps(q) in the safe box, so x is in it
        maybe = np.all((x >= self.safe.lo) & (x <= self.safe.hi), axis=1)
        maybe[ok] &= self._maybe[q0[ok]]
        todo = np.flatnonzero((out < 0) & maybe)
        lim = c.alpha_lo * m.eps
        shape = np.array(m.shape)
        if len(todo) <= 64:  # few points: vectorise over the candidate lattice points
            for i in todo:
                k = k0[i] + self._offsets - m.origin_index
                k = k[np.all((k >= 0) & (k < shape), axis=1)]
                if not len(k):
                    continue
                q = np.ravel_multi_index(tuple(k.T), m.shape)
                q = q[self.winning[q]]
                if not len(q):
                    continue
                v = np.atleast_1d(c.norm(x[i] - m.points[q]))
                j = int(np.argmin(v))
                if v[j] <= lim:
                    out[i] = q[j]
            return out
        for o in self._offsets:  # many points: vectorise over them, nearest offsets first
            if not len(todo):
                break
            k = k0[todo] + o - m.origin_index
            inside = np.all((k >= 0) & (k < shape), axis=1)
            if not inside.any():
                continue
            ii, kk = todo[inside], k[inside]
            q = np.ravel_multi_index(tuple(kk.T), m.shape)
            win = self.winning[q]
            ii, q = ii[win], q[win]
            if not len(ii):
                continue
            close = np.atleast_1d(c.norm(x[ii] - m.points[q])) <= lim
            out[ii[close]] = q[close]
            todo = todo[out[todo] < 0]
        return out

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` is related to a winning symbolic state."""
        return self._witness(x) >= 0

    def safe_input(self, x) -> np.ndarray:
        """An allowed input of a related winning symbolic state (NaN where none)."""
        x = np.atleast_2d(np.asarray(x, float))
        q = self._witness(x)
        out = np.full((len(x), self.model.inputs.shape[1]), np.nan)
        ok = q >= 0
        out[ok] = self.model.inputs[self._first[q[ok]]]
        return out

    def safe_inputs(self, x):
        """``(u, has)`` for all rows of ``x`` at once: :meth:`safe_input` and whether a
        row has a related winning state (the comparison's batched check). Asked in
        chunks of 64 rows: :meth:`_witness` then takes the nearest related point for each
        row, as for a single state (larger batches take the first one in offset order)."""
        x = np.atleast_2d(np.asarray(x, float))
        q = np.concatenate([self._witness(x[a : a + 64]) for a in range(0, len(x), 64)] or [[]])
        q = q.astype(np.int64)
        has = q >= 0
        u = np.full((len(x), self.model.inputs.shape[1]), np.nan)
        u[has] = self.model.inputs[self._first[q[has]]]
        return u, has

    def __call__(self, x):
        return self.safe_input(x)

    @property
    def n_winning(self) -> int:
        """Number of winning symbolic states."""
        return int(self.winning.sum())

    @property
    def guarantee(self) -> Guarantee:
        """:class:`SpecificationSatisfied` (safety of ``safe``) from :meth:`contains`, with
        :meth:`safe_input`, depending on the relation's guarantee. Always ``new_unproven``:
        the static refinement is ddma's [elementary] step (the source refines by feedback
        composition, `tabuada2009verification` Sec. 11.3)."""
        g = self.model.guarantee
        return Guarantee(
            SpecificationSatisfied("safety"),
            sources=(Citation(TABUADA, "Thm. 11.12, 11.26, Sec. 11.3, Thm. 6.6"),),
            depends_on=(g,),
            results=("R-0042",),
            status="new_unproven",
            note="static refinement through R_eps: any related winning lattice point q gives "
            "an allowed input; the successor of x is related to the (winning) successor of q "
            "for every disturbance, and ||x - q|| <= eps keeps x in the safe box [elementary]",
        )


def safety_controller(model: SymbolicModel, safe: Box) -> SafetyController:
    """The maximal safety controller of ``model`` for the lattice points whose
    :math:`\\varepsilon`-ball lies in the box ``safe`` and, when the certificate's Jacobian
    bounds hold only on a region, in that region (greatest fixed point, Tabuada 2009
    Thm. 6.6 on the finite model), as a :class:`SafetyController`."""
    pts, e = model.points, model.eps
    W = np.all((pts - e >= np.asarray(safe.lo, float)) & (pts + e <= np.asarray(safe.hi, float)), 1)
    reg = model.certificate.region
    if reg is not None:
        W &= np.all(
            (pts - e >= np.asarray(reg.lo, float)) & (pts + e <= np.asarray(reg.hi, float)), 1
        )
    ask_carry_over("safety", model)
    res = model.finite_transitions().safety(W)
    return SafetyController(model, safe, res.winning, res.allowed, res.iterations)
