"""Symbolic models of stable linear control systems with disturbances (Pola and Tabuada
2009, Sec. 5).

Catalogue #20 of ddma's abstraction plan (wave 3). A stable linear system
:math:`\\dot x = A x + B u + E w` (or :math:`x^+ = A x + B u + E w`) with a control input
:math:`u` and a disturbance :math:`w` gets a finite symbolic model on a lattice of the state
space whose labels are pairs (control label, disturbance label): the points that the
control and the disturbance can reach from the origin in one sampling period, quantised on
lattices. By superposition a state moves to the lattice points near
:math:`e^{A\\tau} q + a + b`. The model is an alternating approximate bisimulation of the
sampled system (`pola2009symbolic` Thm. 5.2): the control must be chosen before the
disturbance is known, which plain approximate bisimulation (`pola2008approximately`,
:mod:`ddma.methods.incremental_stability`) cannot express (`pola2009symbolic` Example 3.4).

Notation (ddma notation table; source symbols in brackets)
-----------------------------------------------------------

- :math:`M = e^{A\\tau}` (continuous time) or :math:`M = A` (discrete time, one step).
- :math:`\\|z\\|_s = \\max_i |z_i| / s_i`: the infinity norm weighted by a positive scale
  :math:`s` (the source uses :math:`s = 1`); ddma works in the coordinates
  :math:`z = S^{-1} x`, :math:`S = \\operatorname{diag}(s)`, where it is the plain infinity
  norm.
- :math:`c = \\|S^{-1} M S\\|_\\infty` (induced, largest absolute row sum): contraction
  factor; with :math:`s = 1` it is :math:`\\|e^{A\\tau}\\|` of (5.5).
- :math:`\\eta_x` [:math:`\\eta`]: spacing of the state lattice :math:`[\\mathbb R^n]_{\\eta_x}`
  (every point is within :math:`\\eta_x / 2` of it); :math:`\\eta_u`, :math:`\\eta_w`
  [:math:`\\mu`]: spacings of the control and disturbance label lattices.
- :math:`\\mathcal R_A`, :math:`\\mathcal R_B` (5.1): the points reached from 0 in one
  period by the control (zero disturbance) and by the disturbance (zero control).

The result (theory register R-0043)
-----------------------------------

`pola2009symbolic` Thm. 5.2: if :math:`A` is Hurwitz, the label sets :math:`\\mathbb A,
\\mathbb B \\subseteq [\\mathbb R^n]_\\mu` are within Hausdorff distance :math:`\\mu / 2` of
:math:`\\mathcal R_A`, :math:`\\mathcal R_B`, transitions are
:math:`q \\xrightarrow{a, b} p` iff :math:`\\|e^{A\\tau} q + a + b - p\\| \\le \\eta / 2`
(5.3), and

.. math:: \\|e^{A\\tau}\\|\\,\\varepsilon + \\mu + \\eta / 2 < \\varepsilon \\qquad (5.5)

then :math:`R = \\{(x, q) : \\|x - q\\| \\le \\varepsilon\\}` is an alternating
:math:`\\varepsilon`-approximate bisimulation (Def. 3.5) between the sampled system
:math:`T_\\tau(\\Sigma)` (measurable inputs) and the symbolic model.

What ddma computes, and what is its own [elementary] step
---------------------------------------------------------

ddma builds a **sub-model** of the model of Def. 5.1 and keeps the half of the relation that
transfers controllers, condition (iii) of Def. 3.5 (for every symbolic control label there
is a concrete control such that every concrete disturbance is matched by a symbolic one).
It is an :math:`\\varepsilon`-approximate alternating simulation from the symbolic model to
the sampled system, with the disturbance labels folded into the nondeterminism
(`tabuada2009verification` Def. 9.6; Concepts page). Each step keeps that half
[elementary, R-0043 page]:

- control labels: lattice points within :math:`\\eta_u / 2` of an **inner** approximation of
  :math:`\\mathcal R_A` (the points reached with ``pieces`` constant inputs per period,
  exactly; in discrete time all of :math:`\\mathcal R_A = B\\,U`), each with the input
  sequence that reaches its nearest point (the concrete control of the refinement): a subset
  of the full label set :math:`\\{p : d(p, \\mathcal R_A) \\le \\mu/2\\}`, which is one of the
  sets Def. 5.1 allows;
- disturbance labels: lattice points within :math:`\\eta_w / 2` of an **outer** box of
  :math:`\\mathcal R_B` (certified bound on :math:`\\int_0^\\tau |e^{As} E|\\,ds`): a superset of
  a set Def. 5.1 allows; extra disturbance labels only add symbolic successors;
- separate spacings :math:`\\eta_u \\ne \\eta_w` (the proof uses :math:`\\mu/2` once for
  each), giving :math:`c\\,\\varepsilon + (\\eta_u + \\eta_w)/2 + \\eta_x/2 < \\varepsilon`;
- a bounded domain: lattice points in a box; a control label is disabled at a state when a
  successor candidate leaves the box (removing labels keeps the half);
- scale :math:`s \\ne 1` (weighted infinity norm): the source's theorem applied to the
  system in the coordinates :math:`z = S^{-1}x`; ``scale="perron"`` takes :math:`s` = the
  Perron vector of :math:`|M|`, for which every absolute row sum of :math:`S^{-1}|M|S`
  equals the spectral radius :math:`\\rho(|M|)` (direct computation);
- discrete time: the same proof with :math:`e^{A\\tau}` replaced by :math:`A`;
- a constant term :math:`c`: its one-period contribution is added to every successor
  (superposition);
- the safety controller is refined statically through the relation (ddma's step; the
  source shows strategy preservation through Alur et al. 1998);
- reach-avoid, generalized Büchi and automaton goals: :func:`ddma.core.tracking_controller`
  on :meth:`LinearSymbolicModel.relation` (witness: the weighted infinity-norm balls,
  interface: the label's input), a controller that tracks a related lattice point (theory
  register R-0057, R-0058; ``new_unproven``).

Status: the relation is ``published`` in continuous time with :math:`s = 1` (the source's
setting, no constant term, plus the sub-model steps above, which the R-0043 page writes
out); with a scale, a constant term, in discrete time, and for every safety controller,
``new_unproven``. The matrix
exponential and the rounding of the checks are not certified.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import Box, Citation, Guarantee
from ..core.finite_model.finite import FiniteTransitions, IndexBoxTransitions
from ..core.guarantee.guarantees import Assumption, RelationHolds, SpecificationSatisfied
from ..core.relation.goals import Goal, ask_carry_over
from ..core.relation.relations import BallWitness, Distance, InputPoints, Precision, Relation
from ..core.system.exponential import linear_flow, matrix_exponential

__all__ = [
    "LinearSymbolicModel",
    "build_linear_symbolic_model",
    "contraction_factor",
    "perron_scale",
    "disturbance_box",
    "LinearSafetyController",
    "linear_safety_controller",
    "one_step_controller",
]

PT09 = "pola2009symbolic"
TABUADA = "tabuada2009verification"
TOL = 1e-12


def _integral_expm(A, X, h):
    """:math:`\\int_0^h e^{As} X\\,ds`."""
    return linear_flow(A, h, c=X)[2]


def contraction_factor(M, scale=None) -> float:
    """:math:`\\|S^{-1} M S\\|_\\infty` (largest absolute row sum) for
    :math:`S = \\operatorname{diag}(s)`; ``scale=None`` is :math:`s = 1`."""
    M = np.asarray(M, float)
    s = np.ones(len(M)) if scale is None else np.asarray(scale, float)
    return float(np.max(np.abs(M / s[:, None] * s[None, :]).sum(1)))


def perron_scale(M) -> np.ndarray:
    """A positive scale :math:`s` with :math:`|M| s = \\rho(|M|) s` (the Perron vector of the
    absolute matrix, normalised to max 1); every absolute row sum of :math:`S^{-1}|M|S` is
    then :math:`\\rho(|M|)`. A reducible :math:`|M|` (diagonal, triangular) may have a
    Perron vector with (near) zero entries, which would stretch the lattice: when an entry
    is below ``1e-3`` or the plain scale :math:`s = 1` contracts at least as well, the plain
    scale is returned. :func:`contraction_factor` always gives the factor that holds."""
    Ma = np.abs(np.asarray(M, float))
    ones = np.ones(len(Ma))
    vals, vecs = np.linalg.eig(Ma)
    i = int(np.argmax(vals.real))
    v = np.abs(vecs[:, i].real)
    if not np.all(np.isfinite(v)) or np.max(v) == 0:
        return ones
    v = v / np.max(v)
    if np.min(v) < 1e-3 or contraction_factor(Ma, ones) <= contraction_factor(Ma, v):
        return ones
    return v


def disturbance_box(A, E, W: Box, tau: float | None, steps: int = 400):
    """Outer box (centre, half-widths) of :math:`\\mathcal R_B = \\{\\int_0^\\tau
    e^{A(\\tau - s)} E w(s)\\,ds : w(s) \\in W\\}` (``tau=None``: discrete time,
    :math:`\\{E w\\}`, exact box hull).

    Continuous time: centre :math:`\\int_0^\\tau e^{As}ds\\,E w_c`, half-widths
    :math:`\\int_0^\\tau |e^{As} E|\\,ds\\, r` bounded above, piece by piece of length
    :math:`h = \\tau / \\text{steps}`, by
    :math:`h\\,(|e^{A t_k} E| + |e^{A t_k}|(e^{|A| h} - I)|E|)` (from
    :math:`|e^{A\\sigma} - I| \\le e^{|A|\\sigma} - I` entrywise) [elementary]."""
    A, E = np.asarray(A, float), np.asarray(E, float)
    wc = (np.asarray(W.lo, float) + np.asarray(W.hi, float)) / 2
    r = (np.asarray(W.hi, float) - np.asarray(W.lo, float)) / 2
    if tau is None:
        return E @ wc, np.abs(E) @ r
    c = _integral_expm(A, E, tau) @ wc
    h = tau / steps
    step = matrix_exponential(A * h)
    grow = matrix_exponential(np.abs(A) * h) - np.eye(len(A))
    Phi = np.eye(len(A))
    acc = np.zeros_like(E)
    for _ in range(steps):
        acc += h * (np.abs(Phi @ E) + np.abs(Phi) @ grow @ np.abs(E))
        Phi = Phi @ step
    return c, acc @ r


def _lattice_box(lo, hi, h):
    """Integer index ranges of the lattice :math:`h\\mathbb Z^n` in the box [lo, hi]."""
    k_lo = np.ceil(np.asarray(lo, float) / h - 1e-9).astype(np.int64)
    k_hi = np.floor(np.asarray(hi, float) / h + 1e-9).astype(np.int64)
    return k_lo, k_hi


def _grid(k_lo, k_hi):
    shape = tuple(int(v) for v in np.maximum(k_hi - k_lo + 1, 0))
    N = int(np.prod(shape))
    if N == 0:
        return np.zeros((0, len(k_lo)), np.int64), shape
    return np.array(np.unravel_index(np.arange(N), shape)).T + k_lo, shape


def _control_labels(Gs, U: Box, h, max_labels):
    """Lattice points (spacing ``h``) within :math:`h/2` of the zonotope
    :math:`\\{\\sum_k G_k u_k : u_k \\in U\\}`, each with the input sequence of its nearest
    point (LP in the infinity norm)."""
    from scipy.optimize import linprog

    K = len(Gs)
    n, m = Gs[0].shape
    lo_u, hi_u = np.asarray(U.lo, float), np.asarray(U.hi, float)
    uc, ur = (lo_u + hi_u) / 2, (hi_u - lo_u) / 2
    G = np.hstack(Gs)  # (n, K m)
    c = G @ np.tile(uc, K)
    r = np.abs(G) @ np.tile(ur, K)
    k_lo, k_hi = _lattice_box(c - r - h / 2, c + r + h / 2, h)
    idx, _ = _grid(k_lo, k_hi)
    if len(idx) > max_labels:
        raise ValueError(f"{len(idx)} candidate control labels (max {max_labels}); raise eta_u")
    labels, seqs = [], []
    nv = K * m
    # variables (v, t): minimise t s.t. -t <= p - G v <= t, v in U^K
    cost = np.zeros(nv + 1)
    cost[-1] = 1.0
    A_ub = np.vstack([np.hstack([-G, -np.ones((n, 1))]), np.hstack([G, -np.ones((n, 1))])])
    bounds = [(lo, hi) for lo, hi in zip(np.tile(lo_u, K), np.tile(hi_u, K))] + [(0, None)]
    for k in idx:
        p = k * h
        res = linprog(cost, A_ub=A_ub, b_ub=np.concatenate([-p, p]), bounds=bounds,
                      method="highs")  # fmt: skip
        if res.status != 0:  # pragma: no cover - the LP is always feasible and bounded
            continue
        v = np.clip(res.x[:nv], np.tile(lo_u, K), np.tile(hi_u, K))
        # recheck the distance with the clipped inputs (the guarantee uses this value)
        if np.max(np.abs(p - G @ v)) <= h / 2 * (1 + 1e-9):
            labels.append(p)
            seqs.append(v.reshape(K, m))
    if not labels:
        raise ValueError("no control label: the input set reaches no lattice point")
    return np.array(labels), np.array(seqs)


@dataclass(eq=False)
class LinearSymbolicModel:
    """The finite symbolic model of :func:`build_linear_symbolic_model`, in the coordinates
    :math:`z = S^{-1} x`.

    ``points`` (N, n): state lattice points (z); ``controls`` (k, n): control labels (z);
    ``inputs`` (k, pieces, m): the concrete input sequence of each control label;
    ``disturbances`` (l, n): disturbance labels (z); ``succ_lo``, ``succ_hi`` (N, k, L, n):
    integer index boxes of the successor candidates (lattice points within
    :math:`\\eta_x / 2` of :math:`M q + a + b`): one box per disturbance label
    (L = l), or one box for all of them (L = 1) when :math:`\\eta_w \\le \\eta_x`;
    ``drift`` (n,): the contribution of the constant term :math:`c` over one period (z),
    added to every successor; ``enabled`` (N, k): every candidate of every disturbance
    label lies in the domain."""

    points: np.ndarray
    index_lo: np.ndarray
    shape: tuple
    controls: np.ndarray
    inputs: np.ndarray
    disturbances: np.ndarray
    succ_lo: np.ndarray
    succ_hi: np.ndarray
    enabled: np.ndarray
    scale: np.ndarray
    M: np.ndarray
    eps: float
    eta_x: float
    eta_u: float
    eta_w: float
    tau: float | None
    domain: Box
    contraction: float
    hurwitz: bool
    pieces: int = 1
    drift: np.ndarray | None = None
    notes: tuple = field(default_factory=tuple)

    @property
    def n_states(self) -> int:
        """Number of lattice points (symbolic states)."""
        return len(self.points)

    @property
    def n_controls(self) -> int:
        """Number of control labels."""
        return len(self.controls)

    @property
    def n_disturbances(self) -> int:
        """Number of disturbance labels."""
        return len(self.disturbances)

    def to_z(self, x) -> np.ndarray:
        """Coordinates :math:`z = S^{-1} x` of the rows of ``x``."""
        return np.atleast_2d(np.asarray(x, float)) / self.scale

    def flat(self, k) -> np.ndarray:
        """Flat state index of integer lattice indices ``k`` (rows; ``-1`` outside the
        domain's lattice)."""
        k = np.atleast_2d(k) - self.index_lo
        ok = np.all((k >= 0) & (k < np.array(self.shape)), axis=1)
        out = np.full(len(k), -1, np.int64)
        if ok.any():
            out[ok] = np.ravel_multi_index(tuple(k[ok].T), self.shape)
        return out

    def finite_transitions(self, successor_sets: str = "union") -> IndexBoxTransitions:
        """The model as the shared finite contract (:class:`ddma.core.FiniteTransitions`):
        states are the lattice points, inputs the control labels, and the successors of a
        pair the union over disturbance labels of the candidate boxes (index boxes of the
        domain's lattice). A pair is enabled when ``enabled`` holds and every candidate lies
        in the domain. Every synthesis function of ddma (:func:`ddma.safety`,
        :func:`ddma.reach_avoid`, :func:`ddma.generalized_buchi`,
        :func:`ddma.synthesis.omega.product_game` with labels the caller gives) accepts the
        model through it, at the symbolic level.
        ``successor_sets`` is accepted for the contract's interface and has no effect (the
        successors are always the union, as in the paper)."""
        shape = np.array(self.shape)
        lo = self.succ_lo - self.index_lo  # (N, k, L, n)
        hi = self.succ_hi - self.index_lo
        en = self.enabled & np.all((lo >= 0) & (hi < shape), axis=(-1, -2))
        lo = np.where(en[..., None, None], lo, 0)
        hi = np.where(en[..., None, None], hi, 0)
        if lo.shape[2] == 1:
            return IndexBoxTransitions(self.shape, en, lo[:, :, 0], hi[:, :, 0])
        return IndexBoxTransitions(self.shape, en, lo.min(2), hi.max(2), lo, hi, keep_parts=True)

    def successors(self, q: int, a: int) -> np.ndarray:
        """Flat indices of the symbolic successors of state ``q`` under control label ``a``
        (all disturbance labels; ``-1`` marks a candidate outside the domain)."""
        n = self.points.shape[1]
        out = []
        for j in range(self.succ_lo.shape[2]):
            lo, hi = self.succ_lo[q, a, j], self.succ_hi[q, a, j]
            grids = np.meshgrid(*[np.arange(lo[i], hi[i] + 1) for i in range(n)], indexing="ij")
            out.append(self.flat(np.stack([g.ravel() for g in grids], 1)))
        return np.unique(np.concatenate(out))

    def is_published(self) -> bool:
        """Whether the relation's guarantee rests on the source (see the module's Status)."""
        no_drift = self.drift is None or not np.any(self.drift)
        return bool(
            self.tau is not None and np.all(self.scale == 1.0) and self.hurwitz and no_drift
        )

    def as_abstraction(self, system):
        """The record view: a :class:`ddma.core.Abstraction` from the concrete discrete-time
        system ``system`` (the sampled system in continuous time) to this model as a
        :class:`ddma.core.FiniteTransitionSystem` whose states output their lattice points
        :math:`q` (in :math:`z = S^{-1}x`; the concrete outputs are :math:`S^{-1}x`), with
        :meth:`relation` (control label ``a`` answered by its input ``inputs[a]``) and
        :attr:`guarantee` (R-0043). Raises ValueError for a model with several input pieces
        per period (the concrete input is then a sequence, not an input of ``system``).
        Nothing is recomputed."""
        from ..core.guarantee._views import lattice_as_abstraction

        if self.pieces != 1:
            raise ValueError(
                "with several input pieces per period a control label is an input sequence, "
                "not an input of the concrete system"
            )
        return lattice_as_abstraction(
            self, system, points=self.points, inputs=self.inputs[:, 0, :],
            name="ddma.linear_symbolic", scale=self.scale,
            parameters={"eps": float(self.eps), "eta_x": float(self.eta_x),
                        "n_points": int(self.n_states), "n_controls": int(self.n_controls),
                        "n_disturbances": int(self.n_disturbances)},
        )  # fmt: skip

    def relation(self) -> Relation:
        """:math:`R = \\{(q, x) : \\|S^{-1}x - q\\|_\\infty \\le \\varepsilon\\}` as a core
        :class:`~ddma.core.Relation`: an :math:`\\varepsilon`-approximate alternating
        simulation, symbolic model on the left (disturbance labels folded into the
        nondeterminism), infinity-norm distance of the outputs :math:`z = S^{-1}x` and
        :math:`q`; one-sided (the label sets are inner / outer approximations). The witness is
        the box :math:`\\|S^{-1}x - q\\|_\\infty \\le \\varepsilon` around each lattice point, in
        the concrete coordinates :math:`x` (:class:`~ddma.core.BallWitness`, weighted infinity
        norm); with one input piece per period the interface answers control label ``a`` by
        its input ``inputs[a, 0]`` (:class:`~ddma.core.InputPoints`; ddma's choice, F-67),
        with several pieces it is None (the answer is a sequence)."""
        return Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm="inf"),
            precision=Precision(float(self.eps)),
            witness=BallWitness(
                self.points * self.scale, float(self.eps), norm="inf", scale=self.scale
            ),
            interface=InputPoints(self.inputs[:, 0, :]) if self.pieces == 1 else None,
            two_sided=False,
        )

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of :meth:`relation` (R-0043)."""
        lhs = self.contraction * self.eps + (self.eta_u + self.eta_w + self.eta_x) / 2
        assumptions = [
            Assumption(
                "linear_model",
                "the concrete system is the given linear system "
                + (
                    "(continuous time, sampled with period tau, measurable inputs)"
                    if self.tau is not None
                    else "(discrete time)"
                ),
                certified=False,
            ),  # fmt: skip
            Assumption(
                "precision",
                f"c eps + (eta_u + eta_w + eta_x)/2 = {lhs:.6g} < eps = {self.eps:.6g} "
                f"(c = {self.contraction:.6g}, (5.5))",
            ),
            Assumption(
                "rounding",
                "floating-point rounding (matrix exponential, LPs, checks) is not certified",
                certified=False,
            ),
        ]
        if self.tau is not None:
            assumptions.append(
                Assumption(
                    "hurwitz",
                    "A is Hurwitz (the source's hypothesis; (5.5) alone is what the proof uses)",
                    certified=self.hurwitz,
                )
            )
        if self.drift is not None and np.any(self.drift):
            assumptions.append(
                Assumption(
                    "affine_term",
                    "the constant term c is added to every successor by superposition "
                    "[elementary, R-0043]",
                )
            )
        if not np.all(self.scale == 1.0):
            assumptions.append(
                Assumption(
                    "scale",
                    "the relation is in the weighted infinity norm max_i |x_i - s_i q_i| / s_i",
                    parameters={"scale": [float(v) for v in self.scale]},
                )
            )
        published = self.is_published()
        note = (
            "symbolic model of a stable linear system with control and disturbance labels "
            "(Pola-Tabuada 2009 Thm. 5.2, condition (iii) of Def. 3.5; sub-model steps on "
            "the R-0043 page)"
        )
        if not published:
            note += (
                "; rests on ddma's [elementary] steps (discrete time / scale / constant "
                "term, R-0043 page)"
            )
        return Guarantee(
            RelationHolds(self.relation()),
            assumptions=tuple(assumptions),
            sources=(Citation(PT09, "Def. 3.5, 5.1, Thm. 5.2"),),
            results=("R-0043",),
            status=None if published else "new_unproven",
            note=note,
        )


def build_linear_symbolic_model(
    A,
    B,
    E,
    U: Box,
    W: Box,
    domain: Box,
    *,
    eta_x: float,
    eta_u: float,
    eta_w: float | None = None,
    eps: float | None = None,
    tau: float | None = None,
    pieces: int = 1,
    scale=None,
    c=None,
    max_states: int = 1_000_000,
    max_labels: int = 20_000,
    max_transitions: int = 50_000_000,
) -> LinearSymbolicModel:
    """The symbolic model of `pola2009symbolic` Def. 5.1 (sub-model, see the module) of
    :math:`\\dot x = A x + B u + E w + c` sampled with period ``tau`` (``tau=None``: the
    discrete-time system :math:`x^+ = A x + B u + E w + c`), :math:`u \\in U`,
    :math:`w \\in W` (boxes).

    ``domain``: box of the state space (x coordinates) whose lattice points are the
    symbolic states. ``eta_x``, ``eta_u``, ``eta_w`` (default ``eta_u``): lattice spacings
    (state, control labels, disturbance labels; the source's :math:`\\eta`, :math:`\\mu`,
    :math:`\\mu`) in z coordinates. ``eps``: precision (default: the smallest that (5.5)
    allows, times :math:`1 + 10^{-9}`). ``pieces``: constant input pieces per period that
    the control labels are built from (continuous time). ``scale``: ``None`` (the source's
    infinity norm), ``"perron"``, or a positive vector :math:`s`."""
    A = np.atleast_2d(np.asarray(A, float))
    n = len(A)
    B = np.asarray(B, float).reshape(n, -1)
    E = np.asarray(E, float).reshape(n, -1)
    c0 = np.zeros(n) if c is None else np.asarray(c, float).reshape(n)
    eta_w = eta_u if eta_w is None else float(eta_w)
    if min(eta_x, eta_u, eta_w) <= 0:
        raise ValueError("the lattice spacings must be positive")
    if tau is None:
        M, Gs, drift = A, [B], c0
        hurwitz = bool(np.max(np.abs(np.linalg.eigvals(A))) < 1)
        pieces = 1
    else:
        if tau <= 0 or pieces < 1:
            raise ValueError("tau must be positive and pieces >= 1")
        M = matrix_exponential(A * tau)
        h = tau / pieces
        Phi_h = _integral_expm(A, B, h)
        Gs = [matrix_exponential(A * (tau - (k + 1) * h)) @ Phi_h for k in range(pieces)]
        drift = _integral_expm(A, c0[:, None], tau)[:, 0]
        hurwitz = bool(np.max(np.linalg.eigvals(A).real) < 0)
    if isinstance(scale, str):
        if scale != "perron":
            raise ValueError("scale must be None, 'perron' or a vector")
        s = perron_scale(M)
    elif scale is None:
        s = np.ones(n)
    else:
        s = np.asarray(scale, float).reshape(n)
        if np.any(s <= 0):
            raise ValueError("scale must be positive")
    Mz = M / s[:, None] * s[None, :]
    cf = contraction_factor(Mz)
    quant = (eta_x + eta_u + eta_w) / 2
    if cf >= 1:
        raise ValueError(f"contraction factor {cf:.4g} >= 1: (5.5) cannot hold for any eps")
    eps_min = quant / (1 - cf)
    if eps is None:
        eps = eps_min * (1 + 1e-9)
    if not cf * eps + quant < eps:
        raise ValueError(f"(5.5) fails: c eps + quantisation = {cf * eps + quant:.6g} >= eps")
    # labels in z coordinates
    Gz = [G / s[:, None] for G in Gs]
    controls, inputs = _control_labels(Gz, U, eta_u, max_labels)
    drift_z = drift / s  # the constant term c: added to every successor (superposition)
    bc, br = disturbance_box(A, E, W, tau)
    bc, br = bc / s, br / s
    k_lo, k_hi = _lattice_box(bc - br - eta_w / 2, bc + br + eta_w / 2, eta_w)
    bidx, _ = _grid(k_lo, k_hi)
    if len(bidx) > max_labels:
        raise ValueError(f"{len(bidx)} disturbance labels (max {max_labels}); raise eta_w")
    disturbances = bidx * eta_w
    # state lattice
    lo_z = np.asarray(domain.lo, float) / s
    hi_z = np.asarray(domain.hi, float) / s
    i_lo, i_hi = _lattice_box(lo_z, hi_z, eta_x)
    idx, shape = _grid(i_lo, i_hi)
    N = len(idx)
    if N == 0:
        raise ValueError("no lattice point in the domain")
    if N > max_states:
        raise ValueError(f"{N} lattice points (max {max_states}); raise eta_x")
    k = len(controls)
    L = 1 if eta_w <= eta_x * (1 + 1e-9) else len(disturbances)
    if N * k * L > max_transitions:
        raise ValueError(f"{N * k * L} successor boxes (max {max_transitions}); raise the "
                         "spacings")  # fmt: skip
    points = idx * eta_x
    base = points @ Mz.T  # (N, n)
    if eta_w <= eta_x * (1 + 1e-9):
        # the disturbance labels are a full grid with step <= eta_x: per axis the
        # candidate intervals of consecutive labels overlap, so the union over all labels
        # is one box of lattice points [elementary]
        ab_lo = (controls + drift_z + disturbances.min(0))[:, None, :]  # (k, 1, n)
        ab_hi = (controls + drift_z + disturbances.max(0))[:, None, :]
    else:
        ab_lo = ab_hi = (controls + drift_z)[:, None, :] + disturbances[None, :, :]  # (k, l, n)
    s_lo = np.ceil((base[:, None, None, :] + ab_lo[None] - eta_x / 2) / eta_x - 1e-9)
    s_hi = np.floor((base[:, None, None, :] + ab_hi[None] + eta_x / 2) / eta_x + 1e-9)
    s_lo, s_hi = s_lo.astype(np.int64), s_hi.astype(np.int64)
    inside = np.all((s_lo >= i_lo) & (s_hi <= i_hi), axis=-1)  # (N, k, l)
    enabled = inside.all(axis=2)
    return LinearSymbolicModel(
        points, i_lo, shape, controls, inputs, disturbances, s_lo.astype(np.int32),
        s_hi.astype(np.int32), enabled, s, Mz, float(eps), float(eta_x), float(eta_u),
        float(eta_w), tau, domain, cf, hurwitz, int(pieces), drift_z,
    )  # fmt: skip


@dataclass(eq=False)
class LinearSafetyController:
    """A controller of a :class:`LinearSymbolicModel` refined statically through the
    relation (:func:`linear_safety_controller`, :func:`one_step_controller`).

    ``winning`` (N,): symbolic states it is defined on; ``allowed`` (N, k): control labels
    that keep a winning state's successors in the goal (``W`` for safety, the target for one
    step). :meth:`contains` is the related set :math:`\\{x : \\exists q \\text{ winning},
    \\|S^{-1}x - q\\|_\\infty \\le \\varepsilon\\}` (exact); :meth:`input_sequence` gives the
    concrete inputs of an allowed label of a related winning :math:`q`."""

    model: LinearSymbolicModel
    winning: np.ndarray
    allowed: np.ndarray
    spec: str
    goal: Box
    iterations: int = 0

    def __post_init__(self):
        mdl = self.model
        r = int(np.floor(mdl.eps / mdl.eta_x + 1e-9)) + 1
        n = mdl.points.shape[1]
        grids = np.meshgrid(*[np.arange(-r, r + 1)] * n, indexing="ij")
        offs = np.stack([g.ravel() for g in grids], 1)
        self._offsets = offs[np.argsort(np.max(np.abs(offs), 1), kind="stable")]
        self._first = np.where(self.allowed.any(1), self.allowed.argmax(1), -1)

    def _witness(self, x) -> np.ndarray:
        mdl = self.model
        z = mdl.to_z(x)
        k0 = np.rint(z / mdl.eta_x).astype(np.int64)
        out = np.full(len(z), -1, np.int64)
        todo = np.arange(len(z))
        for o in self._offsets:
            if not len(todo):
                break
            q = mdl.flat(k0[todo] + o)
            ok = q >= 0
            ok[ok] &= self.winning[q[ok]]
            ok[ok] &= np.max(np.abs(z[todo[ok]] - mdl.points[q[ok]]), 1) <= mdl.eps * (1 + 1e-12)
            out[todo[ok]] = q[ok]
            todo = todo[~ok]
        return out

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` is related to a winning symbolic state."""
        return self._witness(x) >= 0

    def input_sequence(self, x) -> np.ndarray:
        """(len(x), pieces, m): the input sequence of an allowed control label of a related
        winning symbolic state (NaN where none)."""
        mdl = self.model
        q = self._witness(x)
        out = np.full((len(q),) + mdl.inputs.shape[1:], np.nan)
        ok = q >= 0
        out[ok] = mdl.inputs[self._first[q[ok]]]
        return out

    def safe_input(self, x) -> np.ndarray:
        """The input of :meth:`input_sequence` when there is one piece per period."""
        if self.model.pieces != 1:
            raise ValueError("several input pieces per period: use input_sequence")
        return self.input_sequence(x)[:, 0, :]

    def safe_inputs(self, x):
        """``(u, has)`` for all rows of ``x`` at once: :meth:`safe_input` and whether a
        row has a related winning state (the comparison's batched check)."""
        if self.model.pieces != 1:
            raise ValueError("several input pieces per period: use input_sequence")
        mdl = self.model
        q = self._witness(x)
        has = q >= 0
        u = np.full((len(q), mdl.inputs.shape[-1]), np.nan)
        u[has] = mdl.inputs[self._first[q[has]]][:, 0, :]
        return u, has

    def __call__(self, x):
        return self.safe_input(x)

    @property
    def n_winning(self) -> int:
        """Number of winning symbolic states."""
        return int(self.winning.sum())

    @property
    def guarantee(self) -> Guarantee:
        """:class:`SpecificationSatisfied` from :meth:`contains` with
        :meth:`input_sequence`, depending on the relation's guarantee; always
        ``new_unproven`` (static refinement is ddma's [elementary] step)."""
        return Guarantee(
            SpecificationSatisfied(self.spec),
            sources=(Citation(PT09, "Thm. 5.2, Sec. 6"), Citation(TABUADA, "Thm. 6.6")),
            depends_on=(self.model.guarantee,),
            results=("R-0043",),
            status="new_unproven",
            note="static refinement: any related winning lattice point q gives an allowed "
            "control label; its input sequence takes x to a point related to a successor of "
            "q for every disturbance, and every successor is in the goal [elementary]",
        )


def _balls_in(model: LinearSymbolicModel, box: Box) -> np.ndarray:
    """Lattice points whose relation ball :math:`\\{x : \\|S^{-1}x - q\\|_\\infty \\le
    \\varepsilon\\}` lies in ``box`` (x coordinates; infinite bounds allowed)."""
    s, e = model.scale, model.eps
    lo, hi = (model.points - e) * s, (model.points + e) * s
    return np.all((lo >= np.asarray(box.lo, float)) & (hi <= np.asarray(box.hi, float)), 1)


def linear_safety_controller(model: LinearSymbolicModel, safe: Box) -> LinearSafetyController:
    """The maximal safety controller of ``model`` for the lattice points whose relation ball
    lies in ``safe`` (greatest fixed point, `tabuada2009verification` Thm. 6.6 on the finite
    model), refined statically."""
    # the round-by-round fixed point (counts its rounds), not the faster pointer scan
    ask_carry_over("safety", model)
    res = FiniteTransitions.safety(model.finite_transitions(), _balls_in(model, safe))
    return LinearSafetyController(model, res.winning, res.allowed, "safety", safe, res.iterations)


def one_step_controller(model: LinearSymbolicModel, target: Box) -> LinearSafetyController:
    """The controller for "the state after one period lies in ``target``" (the
    disturbance-rejection problem of `pola2009symbolic` Sec. 6): at each lattice point the
    control labels all of whose successors have their relation ball in ``target``."""
    ask_carry_over(Goal("reach_avoid", horizon=1), model)
    T = _balls_in(model, target)
    allowed = model.finite_transitions().all_in(T)
    return LinearSafetyController(model, allowed.any(1), allowed, "one_step", target)
