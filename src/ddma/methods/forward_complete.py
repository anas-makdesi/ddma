"""Symbolic models of incrementally forward complete control systems (Zamani, Pola, Mazo and
Tabuada 2012), without stability assumptions.

Catalogue #22 of ddma's abstraction plan (wave 3). Unlike the incrementally stable symbolic
models of :mod:`ddma.methods.incremental_stability` and :mod:`ddma.methods.switched_symbolic`, this
construction needs no contraction: it needs only a bound on how fast two trajectories can
separate over one sampling period. The price is nondeterminism: a lattice point gets a
transition to every lattice point near its successor, not only to the nearest one.

Notation (ddma notation table; source symbols in brackets)
-----------------------------------------------------------

- :math:`\\|\\cdot\\|` is the infinity norm throughout (as in the source, Sec. 2.1).
- :math:`\\xi_{x u}(\\tau)`: the point reached from :math:`x` after one sampling period
  :math:`\\tau` under the constant input :math:`u` (the system :math:`S_\\tau(\\Sigma)`).
- Incremental forward completeness (:math:`\\delta`-FC, source Def. 2.2): there are
  :math:`\\beta, \\gamma` with :math:`\\beta(\\cdot, s), \\gamma(\\cdot, s) \\in
  \\mathcal K_\\infty` and :math:`\\|\\xi_{x\\upsilon}(t) - \\xi_{x'\\upsilon'}(t)\\| \\le
  \\beta(\\|x - x'\\|, t) + \\gamma(\\|\\upsilon - \\upsilon'\\|_\\infty, t)` (2.1).
- :math:`[A]_\\eta = \\{a \\in A : a_i = k_i \\eta,\\ k_i \\in \\mathbb Z\\}`: the lattice of
  spacing :math:`\\eta` (every point of :math:`\\mathbb R^n` is within :math:`\\eta/2` of it).
- Quantisation parameters :math:`\\mathsf q = (\\tau, \\eta, \\mu, \\theta)`: sampling time,
  state quantisation, input quantisation, design parameter; :math:`\\varepsilon`: precision.

The result (theory register R-0045)
-----------------------------------

`zamani2012symbolic` Thm. 4.1 (numbering of the journal version, arXiv:1002.0822v4): the
symbolic model :math:`S_{\\mathsf q}(\\Sigma)` with states :math:`[\\mathbb R^n]_\\eta`,
inputs :math:`[\\mathsf U]_\\mu` and a transition :math:`x_{\\mathsf q} \\to x'_{\\mathsf q}`
under :math:`u_{\\mathsf q}` iff

.. math:: \\|\\xi_{x_{\\mathsf q} u_{\\mathsf q}}(\\tau) - x'_{\\mathsf q}\\| \\le
   \\beta(\\theta, \\tau) + \\gamma(\\mu, \\tau) + \\eta \\qquad (4.1)

satisfies :math:`S_{\\mathsf q}(\\Sigma) \\preceq^\\varepsilon_{\\mathcal{AS}} S_\\tau(\\Sigma)
\\preceq^\\varepsilon_{\\mathcal S} S_{\\mathsf q}(\\Sigma)` whenever :math:`\\mu \\le
\\hat\\mu` and :math:`\\eta \\le \\varepsilon \\le \\theta`, with the relation
:math:`R = \\{(x_\\tau, x_{\\mathsf q}) : \\|x_\\tau - x_{\\mathsf q}\\| \\le \\varepsilon\\}`.
With finitely many input curves :math:`\\gamma` is not needed (Remark 4.2); any other
over-approximation of :math:`\\mathbf{Post}_{u}(\\mathcal B_\\varepsilon(x_{\\mathsf q}))`
may replace the ball of radius :math:`\\beta(\\theta, \\tau) + \\gamma(\\mu, \\tau)`
(Remark 4.3). On a box :math:`D` the finite model :math:`S_{\\mathsf q D}(\\Sigma)` keeps the
lattice points in :math:`D` and only the pairs whose successors all lie in :math:`D`; it is
0-alternatingly simulated by :math:`S_{\\mathsf q}(\\Sigma)`, so
:math:`S_{\\mathsf qD}(\\Sigma) \\preceq^\\varepsilon_{\\mathcal{AS}} S_\\tau(\\Sigma)`
(end of Sec. 4).

What ddma computes, and what is its own [elementary] step
---------------------------------------------------------

- :func:`build_symbolic_model`: :math:`S_{\\mathsf qD}(\\Sigma)` literally (lattice
  :math:`[D]_\\eta`, transition rule (4.1) in the ball form of Remark 4.3, disabled pairs),
  stored as a :class:`ddma.methods.symbolic.GridAbstraction` whose cells are the boxes of width
  :math:`\\eta` centred at the lattice points, so :func:`ddma.reach_avoid` and
  :func:`ddma.safety` solve games on it unchanged. ``beta`` may return one radius per
  coordinate (Remark 4.3: a box is another over-approximation of the post of the
  :math:`\\varepsilon`-ball).
- :func:`lipschitz_beta`: :math:`\\beta(r, t) = e^{Lt} r` for a vector field that is globally
  Lipschitz in :math:`x` with constant :math:`L` in the infinity norm, uniformly in
  :math:`u` (`vidyasagar1993nonlinear` Sec. 2.4: hypotheses (26)-(27) of Thm. (25), bound
  (67) in the proof of Thm. (57), from Gronwall's inequality);
  :func:`linear_beta` and :func:`linear_gamma`: the source's (2.2) for :math:`\\dot x = Ax + Bu`.
- Optional per-axis :math:`\\eta_i \\le \\varepsilon_i \\le \\theta_i` and a translated
  lattice (the shared grid of the comparison harness, whose cells need not be cubes): the
  source's proof run per axis (relation :math:`|x_i - q_i| \\le \\varepsilon_i`, i.e. the
  weighted infinity norm :math:`\\max_i |x_i| / \\varepsilon_i`), with ``beta`` bounding the
  successors of the box :math:`|x - q| \\le \\theta` componentwise
  (Remark 4.3) [elementary].
- Optional ``disturbance_radius`` :math:`d`: the concrete system has an additive disturbance
  and the model steps with its centre; :math:`d` bounds the effect on the successor, added to
  the radius of (4.1) (the same proof with one more term) [elementary].
- :meth:`ForwardCompleteModel.cell_guarantee`: for a static controller (the input of the cell
  that holds :math:`x`), "x lies in the closed cell of :math:`x_{\\mathsf q}`" is a feedback
  refinement relation from :math:`S_\\tau(\\Sigma)` to the model when :math:`\\theta \\ge \\eta`:
  the cell has half-width :math:`\\eta/2 \\le \\theta`, so the successor of :math:`x` is within
  :math:`\\beta(\\theta, \\tau)` of the centre successor, and the cell centre that locates it is
  within :math:`\\eta/2 \\le \\eta` of it, hence a successor in (4.1); an enabled pair has all
  those centres in :math:`D` [elementary, R-0045 page]. It lets the harness compare this model
  with the feedback refinement abstractions on the same footing.

Status: the relation is ``published`` (Thm. 4.1, Sec. 4) when the caller declares the flow
exact (``flow_certified``) and the bound certified (``beta_certified``), on the source's
lattice, without disturbance, and with :math:`\\mu \\le \\hat\\mu` whenever ``gamma`` is used;
otherwise it rests on the [elementary] steps above and is ``new_unproven``. The cell
guarantee (static controller) is always ``new_unproven``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..core import Box, Citation, Guarantee
from ..core.guarantee.guarantees import Assumption, RelationHolds
from ..core.relation.relations import CellInputs, Distance, Precision, Relation
from ..core.system.exponential import ExponentialOutOfRange, matrix_exponential, rounding_margin
from .symbolic import GridAbstraction

__all__ = [
    "ForwardCompleteModel",
    "build_symbolic_model",
    "linear_beta",
    "linear_gamma",
    "lipschitz_beta",
]

ZPMT = "zamani2012symbolic"
VIDYASAGAR = "vidyasagar1993nonlinear"
THM = Citation(ZPMT, "Def. 2.2, (4.1), Thm. 4.1, Remarks 4.2-4.3, Sec. 4 (S_qD)")
# relative outward margin on radii (floating-point rounding of the flow and of exp)
_MARGIN = 1e-9


def lipschitz_beta(L: float) -> Callable:
    """:math:`\\beta(r, t) = e^{L t} r`, a valid :math:`\\delta`-FC bound for
    :math:`\\gamma = 0` (same input) when :math:`\\|f(x, u) - f(y, u)\\| \\le L\\|x - y\\|` for
    all :math:`x, y` and :math:`u` in the infinity norm (`vidyasagar1993nonlinear` Sec. 2.4,
    bound (67) in the proof of Thm. (57), under (26)-(27); the input is constant over the
    period, so :math:`f(\\cdot, u)` is a time-invariant vector field). Returns
    ``beta(r, t, u=None)``."""
    L = float(L)
    if L < 0:
        raise ValueError("L must be nonnegative")

    def beta(r, t, u=None):
        return float(np.exp(L * float(t)) * float(np.max(r)))

    beta.source = Citation(VIDYASAGAR, "Sec. 2.4, Thm. (25), (67) in the proof of Thm. (57)")
    return beta


def linear_beta(A) -> Callable:
    """:math:`\\beta(r, t) = \\|e^{At}\\|_\\infty r` for :math:`\\dot x = Ax + Bu`
    (`zamani2012symbolic` (2.2)). Returns ``beta(r, t, u=None)``."""
    A = np.atleast_2d(np.asarray(A, float))

    def beta(r, t, u=None):
        try:
            E = matrix_exponential(A * float(t))
        except ExponentialOutOfRange:
            return float("inf")
        rounding = rounding_margin(A, t)
        if rounding <= _MARGIN:  # covered by the margin of build_symbolic_model
            rounding = 0.0
        return float(np.linalg.norm(E, np.inf) * float(np.max(r))) * (1 + rounding)

    beta.source = Citation(ZPMT, "(2.2)")
    return beta


def linear_gamma(A, B, quad_points: int = 200) -> Callable:
    """:math:`\\gamma(r, t) = (\\int_0^t \\|e^{As} B\\|_\\infty ds)\\, r` for
    :math:`\\dot x = Ax + Bu` (`zamani2012symbolic` (2.2)). The integral is bounded from
    above by a left Riemann sum with ``quad_points`` pieces of width :math:`h`: on
    :math:`[s_k, s_k + h]`, :math:`\\|e^{As}B\\| \\le \\|e^{A(s - s_k)}\\|\\,\\|e^{As_k}B\\| \\le
    e^{\\|A\\| h}\\|e^{As_k}B\\|` [elementary]. Returns ``gamma(r, t)``."""
    A = np.atleast_2d(np.asarray(A, float))
    B = np.atleast_2d(np.asarray(B, float))
    nA = float(np.linalg.norm(A, np.inf))

    def gamma(r, t):
        t = float(t)
        if t <= 0:
            return 0.0
        h = t / quad_points
        s = np.arange(quad_points) * h
        try:
            vals = [np.linalg.norm(matrix_exponential(A * sk) @ B, np.inf) for sk in s]
        except ExponentialOutOfRange:
            return float("inf")
        return float(np.exp(nA * h) * h * np.sum(vals) * float(r))

    gamma.source = Citation(ZPMT, "(2.2)")
    return gamma


class ForwardCompleteModel(GridAbstraction):
    """The finite symbolic model :math:`S_{\\mathsf qD}(\\Sigma)` of `zamani2012symbolic`
    (:func:`build_symbolic_model`), as a grid abstraction: cell ``k`` is the box of width
    ``spacing`` centred at the lattice point ``points[k]``; ``first``/``last`` hold the index
    box of the lattice points that (4.1) makes successors; a pair with a successor outside
    the lattice of ``D`` is disabled (Sec. 4).

    Extra fields: ``points`` (N, n) lattice points; ``inputs`` (p, m) input points;
    ``spacing`` (n,); ``eta``, ``eps``,
    ``theta``, ``tau``, ``mu``; ``post_radius`` (p, n): :math:`\\beta(\\theta, \\tau) +
    \\gamma(\\mu, \\tau)` (+ :math:`d`) per input point; ``radius`` (p, n): unlike the growth
    radius of :class:`~ddma.methods.symbolic.GridAbstraction`, the full radius of (4.1)
    (``post_radius + eta``), the distance from the centre successor to the farthest
    successor lattice point; ``flags``: which [elementary] steps were used."""

    method_name = "ddma.forward_complete"

    def __init__(self, *args, points, spacing, eta, eps, theta, tau, mu, post_radius, flags,
                 assumptions, **kwargs):  # fmt: skip
        super().__init__(*args, **kwargs)
        self.points = points
        self.inputs = np.asarray(self.U.points, float)
        self.spacing = spacing
        self.eta, self.eps, self.theta, self.tau, self.mu = eta, eps, theta, tau, mu
        self.post_radius = post_radius
        self.flags = flags
        self._assumptions = assumptions
        self._zrel = Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm="inf"),
            precision=Precision(eps),
            witness=None,
            interface=CellInputs(self.U),
            two_sided=False,
        )

    def method_parameters(self) -> dict:
        """Plain parameters (lattice, quantisation) for :meth:`as_abstraction`."""
        return {
            "lattice_shape": [int(k) for k in self.X.shape],
            "spacing": [float(h) for h in self.spacing],
            "eta": self.eta,
            "eps": self.eps,
            "theta": self.theta,
            "tau": self.tau,
            "mu": self.mu,
            "n_inputs": int(self.n_inputs),
        }

    def index_of(self, x) -> np.ndarray:
        """Flat index of the lattice point nearest to each row of ``x`` (the cell that
        holds it), ``-1`` outside the lattice's cells."""
        x = np.atleast_2d(np.asarray(x, float))
        origin = self.points[0]
        k = np.rint((x - origin) / self.spacing).astype(np.int64)
        shape = np.asarray(self.X.shape)
        ok = np.all((k >= 0) & (k < shape), axis=1)
        out = np.full(len(x), -1, dtype=np.int64)
        if ok.any():
            out[ok] = np.ravel_multi_index(tuple(k[ok].T), tuple(shape))
        return out

    def as_abstraction(self, system=None):
        """The record view (:meth:`ddma.methods.symbolic.GridAbstraction.as_abstraction`) with the
        cell relation of :meth:`cell_guarantee` (a feedback refinement from the sampled
        system), the relation that grid controllers use. The relation of Thm. 4.1
        (:attr:`relation`, :attr:`guarantee`) compares outputs in one output set, which the
        finite record does not carry, so it stays on this object only."""
        return super().as_abstraction(system)

    def _record_relation(self):
        return self._relation, self.cell_guarantee()

    def is_published(self) -> bool:
        """Whether the relation's guarantee rests on the source alone (module Status)."""
        return not any(self.flags.values())

    @property
    def relation(self) -> Relation:
        """The relation of Thm. 4.1, :math:`R = \\{(x_{\\mathsf q}, x) : \\|x - x_{\\mathsf q}\\|
        \\le \\varepsilon\\}`, read as an :math:`\\varepsilon`-approximate alternating
        simulation from the symbolic model to :math:`S_\\tau(\\Sigma)` (symbolic model on the
        left, same input on both sides; infinity-norm output distance). The other half of
        Thm. 4.1 (an approximate simulation from :math:`S_\\tau(\\Sigma)` to
        :math:`S_{\\mathsf q}(\\Sigma)`) holds on the infinite lattice only: on :math:`D` the
        concrete system can leave :math:`D`, so it is not claimed here (one-sided)."""
        return self._zrel

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of :attr:`relation` (Thm. 4.1 and Sec. 4; R-0045)."""
        published = self.is_published()
        used = [k for k, v in self.flags.items() if v]
        note = (
            "symbolic model of an incrementally forward complete system (Zamani-Pola-Mazo-"
            "Tabuada 2012, Thm. 4.1, finite model S_qD of Sec. 4)"
        )
        if not published:
            note += "; rests on ddma's [elementary] steps: " + ", ".join(used) + " (R-0045)"
        return Guarantee(
            RelationHolds(self.relation),
            assumptions=tuple(self._assumptions),
            sources=(THM,),
            results=("R-0045",),
            status=None if published else "new_unproven",
            note=note,
        )

    @property
    def cell_relation(self) -> Relation:
        """The relation "x lies in the closed cell of the lattice point" as a feedback refinement
        relation from the sampled system (concrete side) to the model (see
        :meth:`cell_guarantee`)."""
        return self._relation

    def cell_guarantee(self) -> Guarantee:
        """Feedback refinement "x in the cell of the lattice point" (needs
        :math:`\\theta \\ge \\eta`, checked by the builder): the static controller "input of
        the cell of x" refines any controller of the model ([elementary], R-0045 page; Reissig
        et al. 2017, Thm. VI.3 for the refinement once the relation holds)."""
        return Guarantee(
            RelationHolds(self.cell_relation),
            assumptions=tuple(self._assumptions),
            sources=(THM, Citation("reissig2017feedback", "Def. V.2, Thm. VI.3")),
            results=("R-0045",),
            status="new_unproven",
            note=(
                "cell half-width eta/2 <= theta, so the successor of x is within "
                "beta(theta, tau) (+ d) of the centre successor; the centre of the cell "
                "holding it is within eta/2 <= eta, hence a successor in (4.1); an enabled "
                "pair has all those centres in D [elementary]"
            ),
        )


def _fmt(v):
    v = np.asarray(v, float)
    return f"{v[0]:g}" if np.ptp(v) == 0 else "(" + ", ".join(f"{x:g}" for x in v) + ")"


def _out(v, per_axis):
    return np.asarray(v, float) if per_axis else float(v[0])


def _input_cover_ok(inputs, U, mu) -> bool:
    """Whether the input points lie in the box ``U`` and every point of ``U`` is within
    ``mu`` (infinity norm) of one: the points form a full product grid and per axis the gaps
    between sorted values (and to the ends) are at most 2 mu [elementary]. This is what the
    proof of Thm. 4.1 uses from :math:`\\mu \\le \\hat\\mu` and :math:`[\\mathsf U]_\\mu`."""
    inputs = np.atleast_2d(inputs)
    tol = 1e-12
    if np.any(inputs < np.asarray(U.lo, float) - tol) or np.any(
        inputs > np.asarray(U.hi, float) + tol
    ):
        return False
    axes = [np.unique(inputs[:, j]) for j in range(inputs.shape[1])]
    if np.prod([len(a) for a in axes]) != len({tuple(r) for r in inputs}):
        return False
    lo, hi = np.asarray(U.lo, float), np.asarray(U.hi, float)
    for j, a in enumerate(axes):
        if a[0] - lo[j] > mu * (1 + 1e-12) or hi[j] - a[-1] > mu * (1 + 1e-12):
            return False
        if len(a) > 1 and np.max(np.diff(a)) > 2 * mu * (1 + 1e-12):
            return False
    return True


def build_symbolic_model(
    step: Callable,
    domain: Box,
    inputs,
    beta: Callable,
    *,
    eta: float,
    tau: float,
    eps: float | None = None,
    theta: float | None = None,
    gamma: Callable | None = None,
    mu: float | None = None,
    input_set: Box | None = None,
    lattice_origin=None,
    disturbance_radius=None,
    flow_certified: bool = False,
    beta_certified: bool = False,
    max_states: int = 5_000_000,
    system=None,
    clip_to: Box | None = None,
) -> ForwardCompleteModel:
    """The finite symbolic model :math:`S_{\\mathsf qD}(\\Sigma)` of `zamani2012symbolic`
    (module docstring).

    - ``step(X, u) -> X+``: the flow :math:`\\xi_{x u}(\\tau)` for the rows of ``X`` (N, n)
      and one input point ``u`` (exact, or say so with ``flow_certified=False``).
    - ``domain``: the box :math:`D`; ``inputs`` (p, m): the input points (the finite input
      curves of Remark 4.2, or the lattice :math:`[\\mathsf U]_\\mu`).
    - ``beta(r, t, u)``: a :math:`\\delta`-FC bound (2.1) for equal inputs, scalar or one
      radius per coordinate (Remark 4.3); called with :math:`r = \\theta`, :math:`t = \\tau`.
    - ``eta``, ``tau``; ``eps`` (default ``eta``) and ``theta`` (default ``eps``) must satisfy
      :math:`\\eta \\le \\varepsilon \\le \\theta` (Thm. 4.1). Each may be a vector, one
      value per axis: then the norm is the weighted infinity norm
      :math:`\\max_i |x_i| / w_i` and the lattice has spacing :math:`\\eta_i` per axis
      [elementary]; ``beta`` is then called with the vector :math:`\\theta` and must bound
      the successors of the box :math:`|x - q| \\le \\theta` componentwise.
    - ``gamma(r, t)`` with ``mu``: the input term of (4.1) when the concrete inputs range over
      the box ``input_set`` (then the input points must lie in it and every point of it must
      be within ``mu`` of one, checked: what the proof of Thm. 4.1 uses; Thm. 4.1's
      :math:`\\mu \\le \\hat\\mu` makes :math:`[\\mathsf U]_\\mu` such a cover).
      Without ``gamma`` the concrete inputs are the input points (Remark 4.2).
    - ``lattice_origin``: lattice points ``lattice_origin + k * eta`` instead of
      :math:`[D]_\\eta` (a translated lattice) [elementary].
    - ``disturbance_radius``: scalar or (n,) bound :math:`d` on the effect of an additive
      disturbance on the successor (the model steps with the centre) [elementary].
    - ``system``: the concrete (sampled) system record for ``as_abstraction``.
    - ``clip_to``: a box (the state set) that the cells are cut to (a
      :class:`ddma.ClippedGrid`; it must contain ``domain`` and lie within the union of the
      lattice cells): the record's concrete side and the cell relation then live on that
      box only, and a pair is enabled only when, besides the rule of Sec. 4, the box of
      radius :math:`\beta(\theta, \tau)` (+ d) around its centre successor lies in it, so
      that every successor of a state of a cell stays in it (fewer enabled pairs keep both
      relations [elementary]; final pass FP-5). Default: the cells are the whole lattice
      cells, which stick out of ``domain`` by half a cell.
    """
    from .. import ClippedGrid, FinitePointPartition, RectangularPartition

    lo, hi = np.asarray(domain.lo, float), np.asarray(domain.hi, float)
    n = lo.size
    tau = float(tau)

    def _vec(v, name):
        v = np.broadcast_to(np.asarray(v, float), (n,)).copy()
        if np.any(~np.isfinite(v)) or np.any(v <= 0):
            raise ValueError(f"{name} must be positive")
        return v

    scalar = np.ndim(eta) == 0 and np.ndim(eps) == 0 and np.ndim(theta) == 0
    eta_v = _vec(eta, "eta")
    eps_v = eta_v.copy() if eps is None else _vec(eps, "eps")
    theta_v = eps_v.copy() if theta is None else _vec(theta, "theta")
    if np.any(eta_v > eps_v * (1 + 1e-12)) or np.any(eps_v > theta_v * (1 + 1e-12)):
        raise ValueError(
            f"Thm. 4.1 needs eta <= eps <= theta, got eta={eta_v.tolist()}, "
            f"eps={eps_v.tolist()}, theta={theta_v.tolist()}"
        )
    per_axis = not (scalar or (np.ptp(eta_v) == 0 and np.ptp(eps_v) == 0 and np.ptp(theta_v) == 0))
    flags = {
        "per-axis quantisation": bool(per_axis),
        "translated lattice": False,
        "disturbance term": False,
        "uncertified flow": not flow_certified,
        "uncertified beta": not beta_certified,
        "cells cut to a box": clip_to is not None,
    }
    spacing = eta_v
    base = np.zeros(n) if lattice_origin is None else np.broadcast_to(
        np.asarray(lattice_origin, float), (n,))  # fmt: skip
    off = base / spacing
    flags["translated lattice"] = bool(np.any(np.abs(off - np.rint(off)) > 1e-9))
    k0 = np.ceil((lo - base) / spacing - 1e-12)
    k1 = np.floor((hi - base) / spacing + 1e-12)
    origin = base + k0 * spacing
    shape = (k1 - k0 + 1).astype(np.int64)
    if np.any(shape < 1):
        raise ValueError("no lattice point in the domain")
    N = int(np.prod(shape))
    if N > max_states:
        raise ValueError(f"{N} lattice points (max {max_states}); raise eta")
    Xp = RectangularPartition.uniform(origin - spacing / 2, origin + (shape - 1 + 0.5) * spacing,
                                      shape)  # fmt: skip
    if clip_to is not None:
        c_lo, c_hi = np.asarray(clip_to.lo, float), np.asarray(clip_to.hi, float)
        tol = 1e-9 * spacing  # the domain's ends may be lattice points up to rounding
        if np.any(c_lo > lo + tol) or np.any(c_hi < hi - tol):
            raise ValueError("clip_to must contain the domain")
        Xp = ClippedGrid(Xp.edges, c_lo, c_hi)
    points = (np.array(np.unravel_index(np.arange(N), tuple(shape))).T * spacing) + origin
    inputs = np.atleast_2d(np.asarray(inputs, float))
    Up = FinitePointPartition(inputs)
    p = len(inputs)

    assumptions = [
        Assumption(
            "delta_fc",
            "beta bounds the distance of two trajectories with the same input at time tau: "
            "||xi_xu(tau) - xi_x'u(tau)||_inf <= beta(||x - x'||_inf, tau) (Def. 2.2)",
            parameters={"source": str(getattr(getattr(beta, "source", None), "key", "caller"))},
            certified=bool(beta_certified),
        ),
        Assumption(
            "flow",
            "step(X, u) is the exact flow xi_xu(tau) (up to floating-point rounding)",
            certified=bool(flow_certified),
        ),
        Assumption(
            "quantisation",
            f"eta = {_fmt(eta_v)} <= eps = {_fmt(eps_v)} <= theta = {_fmt(theta_v)} (Thm. 4.1)",
        ),
    ]
    g_val = 0.0
    if gamma is not None:
        if mu is None or input_set is None:
            raise ValueError("gamma needs mu and input_set")
        if not _input_cover_ok(inputs, input_set, float(mu)):
            raise ValueError(f"the input points do not cover input_set within mu = {mu:g}")
        g_val = float(gamma(float(mu), tau))
        assumptions.append(
            Assumption(
                "input_term",
                f"gamma(mu, tau) = {g_val:.6g} bounds the effect of input curves within mu = "
                f"{mu:g} (Def. 2.2); input points cover the input set within mu (checked)",
                certified=bool(beta_certified),
            )
        )
    d = np.zeros(n)
    if disturbance_radius is not None:
        d = np.broadcast_to(np.asarray(disturbance_radius, float), (n,)).copy()
        if np.any(d < 0):
            raise ValueError("disturbance_radius must be nonnegative")
        if np.any(d > 0):
            flags["disturbance term"] = True
            assumptions.append(
                Assumption(
                    "disturbance",
                    "an additive disturbance moves the successor by at most d = "
                    + ", ".join(f"{v:.4g}" for v in d)
                    + " from the successor with the disturbance centre [elementary]",
                    certified=bool(beta_certified),
                )
            )

    post = np.zeros((p, n))
    for j in range(p):
        b = np.broadcast_to(
            np.asarray(beta(theta_v if per_axis else float(theta_v[0]), tau, inputs[j]), float),
            (n,),
        )
        post[j] = b + g_val + d
    if np.any(~np.isfinite(post)) or np.any(post < 0):
        raise ValueError("beta and gamma must return finite nonnegative radii")
    post = post * (1 + _MARGIN)
    radius = post + eta_v

    enabled = np.zeros((N, p), bool)
    first = np.zeros((N, p, n), np.int32)
    last = np.zeros((N, p, n), np.int32)
    succ = np.zeros((N, p, n))
    tol = 1e-12
    for j in range(p):
        c = np.asarray(step(points, inputs[j]), float).reshape(N, n)
        succ[:, j] = c
        # lattice indices k with |c - (origin + k h)| <= radius, per axis
        f = np.ceil((c - radius[j] - origin) / spacing - tol)
        g = np.floor((c + radius[j] - origin) / spacing + tol)
        enabled[:, j] = np.all(f >= 0, axis=1) & np.all(g <= shape - 1, axis=1)
        if clip_to is not None:  # every successor of a state of the cell stays in the box
            enabled[:, j] &= np.all(c - post[j] >= c_lo, axis=1) & np.all(
                c + post[j] <= c_hi, axis=1
            )
        first[:, j] = np.clip(f, 0, shape - 1)
        last[:, j] = np.clip(g, 0, shape - 1)

    from ..core.relation.relations import CellInputs, CellMembership

    placeholder = Relation(
        "feedback_refinement", "concrete", None, witness=CellMembership(Xp),
        interface=CellInputs(Up),
    )  # fmt: skip
    model = ForwardCompleteModel(
        Xp,
        Up,
        enabled,
        first,
        last,
        radius,
        succ,
        placeholder,
        assumptions[0],
        "transition rule (4.1) of Zamani et al. 2012",
        points=points,
        spacing=spacing,
        eta=_out(eta_v, per_axis),
        eps=_out(eps_v, per_axis),
        theta=_out(theta_v, per_axis),
        tau=tau,
        mu=None if mu is None else float(mu),
        post_radius=post,
        flags=flags,
        assumptions=assumptions,
    )
    model.domain = Box(Xp.lo, Xp.hi)
    from .symbolic import _with_record

    return _with_record(model, system, "ddma.forward_complete")
