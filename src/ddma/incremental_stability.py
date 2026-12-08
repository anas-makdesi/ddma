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
  \\overline\\alpha\\, r` for :math:`r = \\|x - x'\\|`, :math:`\\underline\\alpha =
  \\sqrt{\\lambda_{\\min}(P)}`, :math:`\\overline\\alpha = \\sqrt{\\lambda_{\\max}(P)}`, and
  :math:`|V(x, x') - V(x, x'')| \\le \\gamma \\|x' - x''\\|` with
  :math:`\\gamma = \\overline\\alpha`.
- :math:`[\\mathbb R^n]_\\eta = \\{x : x_i = k_i\\, 2\\eta / \\sqrt n,\\ k_i \\in \\mathbb Z\\}`:
  the lattice whose balls of radius :math:`\\eta` cover :math:`\\mathbb R^n`
  (`tabuada2009verification` Sec. 10.1); its point nearest to any :math:`x` is within
  :math:`\\eta`.
- :math:`\\varepsilon`: precision; :math:`\\eta`: state quantisation; :math:`\\omega`: input
  quantisation; :math:`\\lambda`: decay rate (continuous time), :math:`c` contraction factor
  of :math:`F` (discrete time); :math:`\\sigma`: input gain.

The result (theory register R-0042)
-----------------------------------

`tabuada2009verification` Thm. 11.26 (the nonlinear form of Thm. 11.12 and 11.14; first
published as `pola2008approximately` Thm. 4.1 and 5.1): if :math:`V` decays along pairs of
trajectories, :math:`V(F(x, u), F(x', u')) \\le e^{-\\lambda\\tau} V(x, x') +
\\frac{\\sigma}{\\lambda}\\|u - u'\\|`, and

.. math:: \\eta \\le \\min\\Big\\{\\gamma^{-1}\\big(\\underline\\alpha\\varepsilon
   (1 - e^{-\\lambda\\tau}) - \\tfrac{\\sigma}{\\lambda}\\omega\\big),\\
   \\overline\\alpha^{-1}\\underline\\alpha\\varepsilon\\Big\\}
   \\qquad \\text{(11.32; (11.30) with } \\omega = 0)

then :math:`R_\\varepsilon = \\{(x_{\\tau\\eta}, x_\\tau) : V(x_\\tau, x_{\\tau\\eta}) \\le
\\underline\\alpha\\varepsilon\\}` is an :math:`\\varepsilon`-approximate alternating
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
  :math:`\\|F(x, u) - F(x', u')\\|_P \\le c\\|x - x'\\|_P + s\\|u - u'\\|` with
  :math:`c = \\max_v \\|P^{1/2} J_v P^{-1/2}\\|_2`, :math:`s = \\max_v \\|P^{1/2} J_{u,v}\\|_2`,
  and in continuous time :math:`\\frac{d}{dt} V \\le -\\lambda V + \\sigma\\|u - u'\\|` with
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

Status: ``published`` only in the source's setting (continuous time, bounds on all of
:math:`\\mathbb R^n`, one vertex, i.e. an affine system: Thm. 11.12 / 11.14 literally, no
disturbance); everything else rests on the [elementary] steps above and is
``new_unproven``.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .core import Box, Citation, Guarantee
from .core.guarantees import Assumption, RelationHolds, SpecificationSatisfied
from .core.relations import Distance, Precision, Relation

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


def _gain(P, Vu):
    if Vu is None or Vu.shape[2] == 0:
        return 0.0
    L, _, _ = _sqrtm(P)
    return max(np.linalg.norm(L @ J, 2) for J in Vu)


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
    - ``method``: ``"sdp"`` or ``"given"``; ``info``: solver details.

    ``rate`` and ``input_gain`` are recomputed from ``P`` by eigenvalues and singular values
    at every vertex, whatever produced ``P``.
    """

    P: np.ndarray
    time: str
    rate: float
    input_gain: float
    region: Box | None
    n_vertices: int
    method: str
    info: dict = field(default_factory=dict)

    @property
    def alpha_lo(self) -> float:
        """:math:`\\underline\\alpha = \\sqrt{\\lambda_{\\min}(P)}`."""
        return float(np.sqrt(np.linalg.eigvalsh(self.P)[0]))

    @property
    def alpha_hi(self) -> float:
        """:math:`\\overline\\alpha = \\sqrt{\\lambda_{\\max}(P)}`; also :math:`\\gamma`."""
        return float(np.sqrt(np.linalg.eigvalsh(self.P)[-1]))

    @property
    def gamma(self) -> float:
        """:math:`\\gamma`: :math:`|V(x, x') - V(x, x'')| \\le \\gamma\\|x' - x''\\|`
        (triangle inequality in the :math:`P`-norm)."""
        return self.alpha_hi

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
) -> IncrementalCertificate:
    """A quadratic incremental Lyapunov function from Jacobian bounds (see the module).

    ``Jx_lo``, ``Jx_hi`` (n, n): bounds on :math:`\\partial F / \\partial x` (discrete time:
    of the step map; continuous time: of the vector field) on ``region`` (``None``: on all of
    :math:`\\mathbb R^n`); ``Ju_lo``, ``Ju_hi`` (n, m): bounds on the input Jacobian (for the
    input gain; ``None``: gain 0, enough for the alternating simulation, where both systems
    use the same input).

    ``P`` given: checked only (``method="given"``). Otherwise (CVXPY, ``pip install
    ddma[sdp]``): bisection for the best rate over :math:`P \\succeq I`, then for ``n_rates``
    rates between it and 1 (discrete) or 0 (continuous) the :math:`P` of smallest condition
    number; kept: the one with the largest quantisation per precision,
    :math:`\\underline\\alpha(1 - f) / \\overline\\alpha^2` (:math:`f` = :meth:`step_factor`
    at ``tau``; continuous time without ``tau``: :math:`\\lambda\\underline\\alpha /
    \\overline\\alpha^2`). Rate and gain are recomputed from the kept :math:`P` by
    eigenvalues. ``ValueError`` when no :math:`P` is found (not incrementally stable in any
    quadratic metric over these bounds)."""
    if time not in ("discrete", "continuous"):
        raise ValueError("time must be 'discrete' or 'continuous'")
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
            w = np.linalg.eigvalsh(Pc)
            if time == "discrete":
                f = rate
            elif tau is not None:
                f = np.exp(-rate * tau)
            else:
                return rate * np.sqrt(w[0]) / w[-1]
            return (1 - f) * np.sqrt(w[0]) / w[-1]

        P = max(cands, key=score)
        method, info = "sdp", {"solver": solver, "best_rate": float(best), "n_tried": len(cands)}
    rate = float(_rates(P, Vx, time))
    if time == "discrete" and not rate < 1:
        raise ValueError(f"P does not certify contraction: factor {rate:.6g} >= 1")
    if time == "continuous" and not rate > 0:
        raise ValueError(f"P does not certify contraction: rate {rate:.6g} <= 0")
    return IncrementalCertificate(P, time, rate, float(_gain(P, Vu)), region, len(Vx), method, info)


def _lattice_h(eta_l, n):
    return 2.0 * eta_l / np.sqrt(n)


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
            and self.disturbance == 0
            and self.flow_error_certified
        )

    def relation(self) -> Relation:
        """:math:`R_\\varepsilon` as a core :class:`~ddma.core.Relation`: an
        :math:`\\varepsilon`-approximate alternating simulation, symbolic model on the left,
        Euclidean output (state) distance; two-sided (a bisimulation) only when there is no
        disturbance and ``omega`` is set (constant inputs on an :math:`\\omega`-lattice)."""
        return Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(float(self.eps)),
            witness=None,
            two_sided=bool(self.omega > 0 and self.disturbance == 0),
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
                "vertices (eigenvalues / singular values)",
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
        if c.time == "continuous":
            assumptions.append(
                Assumption(
                    "flow_error",
                    f"the numerical flow is within rho = {self.flow_error:.3g} of the true "
                    "flow at tau",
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
    h = _lattice_h(eta_l, n)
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
    winning state winning. :meth:`contains` is a subset of the certified set
    :math:`\\{x : \\exists q \\text{ winning}, V(x, q) \\le \\underline\\alpha\\varepsilon\\}`,
    decided through the nearest lattice point (see ``_dilate``); :meth:`safe_input` gives
    the input of the witness :math:`q`."""

    model: SymbolicModel
    safe: Box
    winning: np.ndarray
    allowed: np.ndarray
    iterations: int

    def __post_init__(self):
        self._first = np.where(self.allowed.any(1), self.allowed.argmax(1), -1)
        self._cover = self._dilate()

    def _dilate(self) -> np.ndarray:
        """For each lattice point k, a winning q with
        :math:`\\|k - q\\|_P \\le \\underline\\alpha\\varepsilon - \\overline\\alpha
        (\\eta - \\rho)` (``-1``: none). Every x whose nearest lattice point is k is then
        within :math:`\\underline\\alpha\\varepsilon` of q in the :math:`P`-norm (the
        nearest point is within :math:`\\eta - \\rho` in the Euclidean norm), so
        :meth:`contains` is a sound subset of the certified set; with a non-positive radius
        nothing is covered."""
        m, c = self.model, self.model.certificate
        rad = c.alpha_lo * m.eps - c.alpha_hi * (m.eta - m.flow_error)
        cover = np.full(m.n_states, -1, np.int64)
        if rad <= 0 or not self.winning.any():
            return cover
        n = len(m.shape)
        r = int(np.floor(rad / (c.alpha_lo * m.spacing)))
        offs = np.array(list(itertools.product(range(-r, r + 1), repeat=n)), np.int64)
        offs = offs[c.norm(offs * m.spacing) <= rad]
        offs = offs[np.argsort(c.norm(offs * m.spacing), kind="stable")][::-1]
        W = self.winning.reshape(m.shape)
        C = cover.reshape(m.shape)
        flat = np.arange(m.n_states).reshape(m.shape)
        for o in offs:  # farthest first, so the nearest witness is written last
            src = tuple(slice(max(0, -oi), s - max(0, oi)) for oi, s in zip(o, m.shape))
            dst = tuple(slice(max(0, oi), s - max(0, -oi)) for oi, s in zip(o, m.shape))
            # cover[k] = q for k = q + o, q winning
            w = W[src]
            C[dst][w] = flat[src][w]
        return C.reshape(-1)

    def _witness(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        q = self.model.index_of(x)
        out = np.full(len(x), -1, np.int64)
        ok = q >= 0
        out[ok] = self._cover[q[ok]]
        return out

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` is related to a winning symbolic state."""
        return self._witness(x) >= 0

    def safe_input(self, x) -> np.ndarray:
        """The input of the nearest related winning symbolic state (NaN where none)."""
        x = np.atleast_2d(np.asarray(x, float))
        q = self._witness(x)
        out = np.full((len(x), self.model.inputs.shape[1]), np.nan)
        ok = q >= 0
        out[ok] = self.model.inputs[self._first[q[ok]]]
        return out

    def __call__(self, x):
        return self.safe_input(x)

    @property
    def n_winning(self) -> int:
        """Number of winning symbolic states."""
        return int(self.winning.sum())

    @property
    def guarantee(self) -> Guarantee:
        """:class:`SpecificationSatisfied` (safety of ``safe``) from :meth:`contains`, with
        :meth:`safe_input`, depending on the relation's guarantee."""
        g = self.model.guarantee
        return Guarantee(
            SpecificationSatisfied("safety"),
            sources=(Citation(TABUADA, "Thm. 11.12, 11.26, Sec. 11.3"),),
            depends_on=(g,),
            results=("R-0042",),
            status=None if self.model.is_published() else "new_unproven",
            note="static refinement through R_eps: a related winning lattice point q gives "
            "its input; the successor of x is related to the (winning) successor of q, and "
            "||x - q|| <= eps keeps x in the safe box [elementary]",
        )


def safety_controller(model: SymbolicModel, safe: Box, max_iter: int | None = None):
    """The maximal safety controller of ``model`` for the lattice points whose
    :math:`\\varepsilon`-ball lies in the box ``safe`` (greatest fixed point, Tabuada 2009
    Thm. 6.6 on the finite model), as a :class:`SafetyController`."""
    pts, e = model.points, model.eps
    W = np.all((pts - e >= np.asarray(safe.lo, float)) & (pts + e <= np.asarray(safe.hi, float)), 1)
    S = model.successor
    it = 0
    while True:
        it += 1
        ok = (S >= 0) & np.where(S >= 0, W[np.maximum(S, 0)], False)
        Wn = W & ok.any(1)
        if np.array_equal(Wn, W) or (max_iter and it >= max_iter):
            W = Wn
            break
        W = Wn
    ok = (S >= 0) & np.where(S >= 0, W[np.maximum(S, 0)], False) & W[:, None]
    return SafetyController(model, safe, W, ok, it)
