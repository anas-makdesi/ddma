"""Interval reachability (TIRA): box over-approximations of reachable sets as successor oracles.

Methods of Meyer, Devonport and Arcak: the toolbox paper [meyer2019tira] (HSCC 2019) and the
book [meyer2021interval] (SpringerBriefs 2021), which states them in one frame. The systems
are

- discrete time: :math:`x^+ = F(x, u, w)`, one step;
- continuous time: :math:`\\dot x = f(x, u, w)` over one period :math:`\\tau` with the input
  :math:`u` held constant, every disturbance signal :math:`w : [0, \\tau] \\to W`
  (sampled-data mixed monotonicity: constant :math:`w` only);

with a box of initial states :math:`[\\underline x, \\overline x]` and a disturbance box
:math:`W = [\\underline w, \\overline w]` (the sources' input :math:`p`; ddma writes
:math:`w` for it and keeps :math:`u` for the control input, a point per call). Each method
returns a box containing the reachable set (Problems 1.1 and 1.2 of the book; Problems 1-2
of [meyer2019tira]):

- :class:`MonotoneReachability`: two successors at opposite corners, for systems monotone
  with respect to orthants (book Props. 3.1, 3.2; [meyer2019tira] App. A, Prop. 13); the box
  is tight. :func:`orthant_signs` finds the orthants from a sign pattern (TIRA solves the
  same equations in GF(2)).
- :class:`MixedMonotoneReachability`: a decomposition function built from Jacobian bounds
  (book eqs. (4.2)-(4.6) with the shifting matrices of App. A; [meyer2019tira] eqs. (5)-(6),
  (8)); discrete time: two evaluations (book Prop. 4.2; [meyer2019tira] Prop. 11);
  continuous time: one trajectory of the :math:`2n`-dimensional embedding system (book
  Prop. 4.1, eq. (4.1); [meyer2019tira] Prop. 6, eq. (7)).
- :class:`SampledDataMixedMonotone`: discrete-time mixed monotonicity of the sampled flow
  with bounds on its sensitivity matrices (book Prop. 5.1; [meyer2019tira] Prop. 9;
  [meyer2018sampled]); the bounds from interval analysis (:func:`sensitivity_bounds_interval`,
  book Prop. 5.2, sound) or from sampling (:func:`sensitivity_bounds_sampled`, book Sec. 5.3,
  no guarantee).
- :class:`GrowthBoundReachability`: the centre's successor plus or minus a growth bound
  (book Sec. 6.1, 6.3; [meyer2019tira] Prop. 4; the growth bound of
  [reissig2017feedback] Thm. VIII.5, :class:`ddma.methods.symbolic.LipschitzGrowthBound`).
- :func:`select_method`: the choice of TIRA's hub function ([meyer2019tira] Algorithm 1).

Every class is a :class:`ddma.core.oracles.SuccessorOracle` (``box_image``, ``assumption``,
``sources``), so :func:`ddma.core.oracles.build_oracle_abstraction` turns it into a finite
abstraction (book Ch. 10, eq. (10.2)).

**Correction.** The book's choice of the evaluation points of the decomposition function,
eqs. (4.3), (4.4), (4.6), (5.4) (":math:`x_j` if :math:`L_{x,ij} \\ge 0`, :math:`\\hat x_j`
otherwise"), fails for an entry whose range is nonpositive and needs no shift: App. A gives
:math:`L_{x,ij} = 0` there, so the rule picks :math:`x_j` although :math:`J_{ij} \\le 0`, and
the decomposition function is then increasing in :math:`\\hat x_j` (for
:math:`F(x) = -1.5 x` on :math:`[0, 1]` with bounds :math:`[-2, -1]`, Prop. 4.2 returns the
inverted interval :math:`[0, -1.5]`). ddma uses the rule of [meyer2019tira], eqs. (6) and
(8): :math:`x_j` with :math:`\\alpha_{ij} = \\max(0, -\\underline J_{ij})` when the centre of
:math:`[\\underline J_{ij}, \\overline J_{ij}]` is nonnegative, else :math:`\\hat x_j` with
:math:`\\alpha_{ij} = \\max(0, \\overline J_{ij})`; that is the published rule, and it gives
the book's shifts (App. A) with the evaluation point chosen by the sign of the shifted
range. See docs/methods/meyer2021interval.md.

Numerical integration (continuous-time methods) uses SciPy's adaptive Runge-Kutta solver;
like TIRA ("the associated errors are currently neglected", [meyer2019tira] Sec. 2), the
integration error is not bounded, so those guarantees carry an uncertified integration
assumption.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import numpy as np

from ..core import Assumption, Citation, Guarantee, ModelContainment
from ..core.oracles import oracle_guarantee

__all__ = [
    "GrowthBoundReachability",
    "JacobianBounds",
    "MixedMonotoneReachability",
    "MonotoneReachability",
    "SampledDataMixedMonotone",
    "decomposition_points",
    "ode_flow",
    "orthant_signs",
    "select_method",
    "sensitivity_bounds_interval",
    "sensitivity_bounds_sampled",
]

BOOK = "meyer2021interval"
TIRA = "meyer2019tira"
SDMM_PAPER = "meyer2018sampled"
DT_MONO = Citation(BOOK, "Assumption 3.1, Prop. 3.1 (discrete-time monotonicity)")
CT_MONO = Citation(BOOK, "Assumption 3.2, Prop. 3.2 (continuous-time monotonicity)")
CT_MONO_TIRA = Citation(TIRA, "App. A, Assumption 12, Prop. 13")
CT_MM = Citation(BOOK, "Assumption 4.1, eqs. (4.1)-(4.2), Prop. 4.1")
CT_MM_TIRA = Citation(TIRA, "Assumption 5, eqs. (5)-(7), Prop. 6")
DT_MM = Citation(BOOK, "Assumption 4.2, eq. (4.5), Prop. 4.2")
DT_MM_TIRA = Citation(TIRA, "Assumption 10, Prop. 11")
POINTS = Citation(TIRA, "eqs. (6), (8) (evaluation points and shifts)")
SHIFT = Citation(BOOK, "App. A (shifting a bounded variable)")
SD_MM = Citation(BOOK, "Assumption 5.1, eqs. (5.1)-(5.3), Prop. 5.1")
SD_MM_TIRA = Citation(TIRA, "Assumption 8, eq. (8), Prop. 9")
SENS_IA = Citation(BOOK, "Assumption 5.2, Prop. 5.2 (with Prop. 2.2)")
SENS_SAMPLED = Citation(BOOK, "Sec. 5.3, eq. (5.6) (sampling; not an over-approximation)")
GROWTH = Citation(BOOK, "Sec. 6.1, Prop. 6.1; Assumption 6.3, Prop. 6.3, eq. (6.5)")
GROWTH_TIRA = Citation(TIRA, "Assumption 3, eq. (4), Prop. 4")
HUB = Citation(TIRA, "Sec. 4, Algorithm 1 (hub function)")

#: relative outward margin on every returned box (floating-point rounding; the bounds are
#: not outward-rounded)
MARGIN = 1e-12

#: most box dimensions for which :func:`sensitivity_bounds_sampled` adds all corners
MAX_CORNER_DIM = 12


def _widen(lo, hi):
    return lo - MARGIN * (1 + np.abs(lo)), hi + MARGIN * (1 + np.abs(hi))


def _rows(a, k: int, m: int) -> np.ndarray:
    if m == 0:
        return np.zeros((k, 0))
    a = np.asarray(a, float)
    if a.ndim == 2 and a.shape[0] == k:
        return a.reshape(k, m)
    return np.broadcast_to(a.reshape(-1, m)[0] if a.size == m else a.reshape(k, m), (k, m))


def _box(W, n_w: int):
    """``(lo, hi)`` of length ``n_w`` (zeros when ``W`` is None and n_w == 0)."""
    if W is None:
        if n_w:
            raise ValueError("W is required when the system has disturbance coordinates")
        return np.zeros(0), np.zeros(0)
    lo, hi = (W.lo, W.hi) if hasattr(W, "lo") else W
    lo = np.broadcast_to(np.asarray(lo, float), (n_w,)).copy()
    hi = np.broadcast_to(np.asarray(hi, float), (n_w,)).copy()
    if np.any(lo > hi):
        raise ValueError("W needs lo <= hi")
    return lo, hi


def _cells(lo, hi, n: int):
    lo = np.atleast_2d(np.asarray(lo, float))
    hi = np.atleast_2d(np.asarray(hi, float))
    if lo.shape != hi.shape or lo.shape[1] != n or np.any(lo > hi):
        raise ValueError(f"boxes must be (k, {n}) arrays with lo <= hi")
    return lo, hi


def _inputs(u, k: int, n_u: int):
    if u is None:
        return np.zeros((k, n_u))
    u = np.atleast_2d(np.asarray(u, float))
    if u.shape[0] == 1 and k > 1:
        u = np.broadcast_to(u, (k, u.shape[1]))
    if u.shape[0] != k:
        raise ValueError("u needs one row per box (or one row)")
    return u


# ------------------------------------------------------------------ Jacobian bounds


@dataclasses.dataclass(frozen=True)
class JacobianBounds:
    """Elementwise bounds on :math:`\\partial F/\\partial x` (``x_lo``, ``x_hi``, (n, n))
    and :math:`\\partial F/\\partial w` (``w_lo``, ``w_hi``, (n, n_w); ``None`` when there
    is no disturbance). Leading batch axes (k, ...) give one set of bounds per box (local
    bounds, as in the book's Sec. 10.2). Entries may be infinite on one side (Assumptions
    4.1, 4.2, 5.1 need each entry bounded on one side only); in continuous time the diagonal
    of ``x`` is not used (Assumption 4.1) and may be :math:`\\pm\\infty`.

    - ``origin``: where the bounds come from; ``certified``: whether they are known to hold
      (False for estimated bounds, e.g. :func:`sensitivity_bounds_sampled`).
    """

    x_lo: np.ndarray
    x_hi: np.ndarray
    w_lo: np.ndarray | None = None
    w_hi: np.ndarray | None = None
    origin: str = ""
    certified: bool = True

    def __post_init__(self):
        for a in ("x_lo", "x_hi", "w_lo", "w_hi"):
            v = getattr(self, a)
            if v is not None:
                object.__setattr__(self, a, np.asarray(v, float))
        if self.x_lo.shape != self.x_hi.shape or self.x_lo.shape[-1] != self.x_lo.shape[-2]:
            raise ValueError("x_lo and x_hi must be square (..., n, n) of the same shape")
        if (self.w_lo is None) != (self.w_hi is None):
            raise ValueError("give both w_lo and w_hi or neither")
        if self.w_lo is not None and self.w_lo.shape != self.w_hi.shape:
            raise ValueError("w_lo and w_hi must have the same shape")
        for lo, hi in ((self.x_lo, self.x_hi), (self.w_lo, self.w_hi)):
            if lo is not None and (np.any(lo > hi) or np.any(np.isnan(lo)) or np.any(np.isnan(hi))):
                raise ValueError("Jacobian bounds need lo <= hi")

    @property
    def n(self) -> int:
        """State dimension."""
        return self.x_lo.shape[-1]

    @property
    def n_w(self) -> int:
        """Disturbance dimension."""
        return 0 if self.w_lo is None else self.w_lo.shape[-1]

    def batched(self, k: int) -> JacobianBounds:
        """The bounds with a leading axis of length ``k``."""

        def b(a, shape):
            if a is None:
                return None
            return np.broadcast_to(a, (k,) + shape) if a.ndim == len(shape) else a

        n, n_w = self.n, self.n_w
        return dataclasses.replace(
            self,
            x_lo=b(self.x_lo, (n, n)),
            x_hi=b(self.x_hi, (n, n)),
            w_lo=b(self.w_lo, (n, n_w)) if n_w else None,
            w_hi=b(self.w_hi, (n, n_w)) if n_w else None,
        )


def decomposition_points(J_lo, J_hi, *, skip_diagonal: bool = False):
    """``(alpha, hat)`` of the decomposition function from elementwise bounds
    :math:`[\\underline J, \\overline J]` (any shape (..., n_out, n_in)): output :math:`i`
    evaluates the map at :math:`\\xi^i_j = \\hat x_j` where ``hat[..., i, j]``, else
    :math:`x_j`, and adds :math:`\\alpha_{ij}(x_j - \\hat x_j)`, with

    - :math:`\\alpha_{ij} = \\max(0, -\\underline J_{ij})`, :math:`x_j` when
      :math:`\\underline J_{ij} + \\overline J_{ij} \\ge 0` (the centre is nonnegative) or the
      entry is unbounded above;
    - :math:`\\alpha_{ij} = \\max(0, \\overline J_{ij})`, :math:`\\hat x_j` otherwise.

    This is [meyer2019tira] eqs. (6), (8); :math:`\\alpha_{ij}` is the shift
    :math:`|L_{ij}|` of the book's App. A (the smaller of the two one-sided shifts). The
    result is increasing in :math:`x_j` and decreasing in :math:`\\hat x_j` whenever
    :math:`J_{ij}` stays in its bounds [elementary: the partial derivatives are
    :math:`J_{ij} + \\alpha_{ij} \\ge 0` and :math:`-\\alpha_{ij} \\le 0` in the first case,
    :math:`\\alpha_{ij} \\ge 0` and :math:`J_{ij} - \\alpha_{ij} \\le 0` in the second].
    ``skip_diagonal``: continuous time (Assumption 4.1 puts no condition on
    :math:`J_{ii}`): the diagonal uses :math:`x_i` with :math:`\\alpha_{ii} = 0`, and its bounds
    may be infinite. Raises ``ValueError`` for an entry unbounded on both sides."""
    J_lo = np.asarray(J_lo, float)
    J_hi = np.asarray(J_hi, float)
    if J_lo.shape != J_hi.shape or np.any(J_lo > J_hi):
        raise ValueError("J_lo and J_hi must have the same shape with J_lo <= J_hi")
    fin_lo, fin_hi = np.isfinite(J_lo), np.isfinite(J_hi)
    with np.errstate(invalid="ignore"):
        centre_ok = np.where(fin_lo & fin_hi, J_lo + J_hi >= 0, fin_lo)
    lower = fin_lo & centre_ok
    upper = ~lower & fin_hi
    diag = np.zeros(J_lo.shape, bool)
    if skip_diagonal:
        if J_lo.shape[-1] != J_lo.shape[-2]:
            raise ValueError("skip_diagonal needs square bounds")
        diag = np.broadcast_to(np.eye(J_lo.shape[-1], dtype=bool), J_lo.shape)
    bad = ~(lower | upper) & ~diag
    if np.any(bad):
        idx = np.argwhere(bad)[0]
        raise ValueError(
            f"Jacobian entry {tuple(int(i) for i in idx)} is unbounded on both sides: no "
            "decomposition (Assumptions 4.1, 4.2, 5.1 need a one-sided bound)"
        )
    with np.errstate(invalid="ignore"):
        alpha = np.where(lower, np.maximum(0.0, -J_lo), np.where(upper, np.maximum(0.0, J_hi), 0.0))
    hat = upper & ~diag
    alpha = np.where(diag, 0.0, alpha)
    return alpha, hat


def _decomposition(F, x, w, xh, wh, u, ax, hx, aw, hw):
    """:math:`g_i(x, w, \\hat x, \\hat w) = F_i(\\xi^i, u, \\pi^i) + \\alpha^i (x - \\hat x)
    + \\beta^i (w - \\hat w)` for rows (book eqs. (4.2), (4.5), (5.3); [meyer2019tira] eq. (5))
    with per-row ``(alpha, hat)`` of :func:`decomposition_points`: n evaluations of F per
    row (output i from evaluation i)."""
    k, n = x.shape
    n_w = w.shape[1]
    Z = np.where(hx, xh[:, None, :], x[:, None, :])  # (k, n_out, n)
    Wv = np.where(hw, wh[:, None, :], w[:, None, :]) if n_w else np.zeros((k, n, 0))
    U = np.repeat(u, n, axis=0)
    Y = np.asarray(F(Z.reshape(k * n, n), U, Wv.reshape(k * n, n_w)), float).reshape(k, n, n)
    out = np.einsum("kii->ki", Y) + np.einsum("kij,kj->ki", ax, x - xh)
    if n_w:
        out = out + np.einsum("kij,kj->ki", aw, w - wh)
    return out


# ------------------------------------------------------------------ flows


def ode_flow(
    f: Callable, tau: float, *, rtol: float = 1e-9, atol: float = 1e-11, method: str = "RK45"
):
    """The flow over ``tau`` of :math:`\\dot x = f(x, u, w)` with ``u`` and ``w`` held
    constant: ``flow(x, u, w) -> (k, n)`` for rows ``x`` (k, n), ``u`` (k, m), ``w``
    (k, n_w), integrating all rows as one system with :func:`scipy.integrate.solve_ivp`
    (``method``, ``rtol``, ``atol``). The integration error is not bounded (as in TIRA,
    [meyer2019tira] Sec. 2)."""
    from scipy.integrate import solve_ivp

    tau = float(tau)
    if not tau > 0:
        raise ValueError("tau must be positive")

    def flow(x, u=None, w=None):
        x = np.atleast_2d(np.asarray(x, float))
        k, n = x.shape
        u = np.zeros((k, 0)) if u is None else np.atleast_2d(np.asarray(u, float))
        w = np.zeros((k, 0)) if w is None else np.atleast_2d(np.asarray(w, float))
        u = np.broadcast_to(u, (k, u.shape[1]))
        w = np.broadcast_to(w, (k, w.shape[1]))

        def rhs(_t, y):
            return np.asarray(f(y.reshape(k, n), u, w), float).ravel()

        sol = solve_ivp(rhs, (0.0, tau), x.ravel(), method=method, rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"integration failed: {sol.message}")
        return sol.y[:, -1].reshape(k, n)

    flow.tau = tau
    flow.integration = {"solver": method, "rtol": rtol, "atol": atol}
    return flow


def _flow_integration(flow, integration=None):
    """The integration settings of a flow for the assumption: None when the flow says it is
    exact (attribute ``exact = True``), else the given or the flow's settings, else a note
    that the caller's flow is a numerical solution of unknown accuracy."""
    if getattr(flow, "exact", False):
        return None
    return integration or getattr(flow, "integration", None) or {"solver": "caller's flow"}


def _integration_assumption(integration: dict, tau: float) -> Assumption:
    return Assumption(
        name="integration",
        statement=f"the numerical solution over tau = {tau} ({integration}) equals the exact "
        "flow; its error is not bounded (as in TIRA, meyer2019tira Sec. 2), and the "
        "solutions exist and are unique",
        origin="given",
        parameters=dict(integration),
        certified=False,
    )


def _merge(name: str, parts, source: Citation, parameters: dict | None = None) -> Assumption:
    """One :class:`Assumption` from several (statements joined, certified if all are)."""
    parts = [p for p in parts if p is not None]
    results = tuple(r for p in parts for r in p.results)
    return Assumption(
        name=name,
        statement="; ".join(p.statement for p in parts),
        origin="estimated" if any(p.origin == "estimated" for p in parts) else "given",
        parameters=dict(parameters or {}),
        certified=all(p.certified for p in parts),
        source=source,
        results=results,
    )


class _Oracle:
    """Shared parts: ``guarantee``, ``successor_box`` (the :class:`ddma.core.BoxDynamics`
    form for point inputs)."""

    name = ""
    sources: tuple = ()

    @property
    def guarantee(self) -> Guarantee:
        """:class:`ddma.core.ModelContainment` of one answer under :meth:`assumption`."""
        return oracle_guarantee(self)

    def successor_box(self, x_lo, x_hi, u_lo=None, u_hi=None):
        """:class:`ddma.core.BoxDynamics`: rows ``(lo, hi)``; the input box must be a point
        (``u_lo == u_hi``): the control input is held, not uncertain."""
        if u_lo is not None and u_hi is not None and np.any(np.asarray(u_lo) != np.asarray(u_hi)):
            raise ValueError("the control input must be a point (u_lo == u_hi); put "
                             "uncertain inputs in the disturbance box W")  # fmt: skip
        return self.box_image(x_lo, x_hi, u_lo)


# ------------------------------------------------------------------ monotone


def orthant_signs(x_signs, w_signs=None, *, continuous: bool = False):
    """Orthants for which a sign pattern is monotone (book Assumptions 3.1, 3.2;
    [meyer2019tira] Assumption 12): ``(eps, delta)`` (0/1 vectors) with
    :math:`(-1)^{\\varepsilon_i + \\varepsilon_j} s^x_{ij} \\ge 0` and
    :math:`(-1)^{\\varepsilon_i + \\delta_k} s^w_{ik} \\ge 0`, or ``None`` when none exist.

    ``x_signs`` (n, n), ``w_signs`` (n, n_w): +1, -1 or 0 (no dependence) per partial
    derivative, constant on the domain. ``continuous``: the diagonal is ignored (Assumption
    3.2); otherwise every diagonal sign must be nonnegative (Assumption 3.1). The conditions
    are parity equations :math:`\\varepsilon_i \\oplus \\varepsilon_j = [s_{ij} < 0]` (TIRA
    solves them in GF(2)); ddma solves them by propagating parities over the sign graph
    [elementary]."""
    sx = np.asarray(x_signs, float)
    n = sx.shape[0]
    sw = np.zeros((n, 0)) if w_signs is None else np.asarray(w_signs, float).reshape(n, -1)
    n_w = sw.shape[1]
    if not continuous and np.any(np.diag(sx) < 0):
        return None
    # nodes 0..n-1 states, n..n+n_w-1 disturbances; edges with parity
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n + n_w)]
    for i in range(n):
        for j in range(n):
            if i != j and sx[i, j] != 0:
                p = int(sx[i, j] < 0)
                adj[i].append((j, p))
                adj[j].append((i, p))
        for k in range(n_w):
            if sw[i, k] != 0:
                p = int(sw[i, k] < 0)
                adj[i].append((n + k, p))
                adj[n + k].append((i, p))
    val = [-1] * (n + n_w)
    for s in range(n + n_w):
        if val[s] >= 0:
            continue
        val[s] = 0
        stack = [s]
        while stack:
            a = stack.pop()
            for b, p in adj[a]:
                want = val[a] ^ p
                if val[b] < 0:
                    val[b] = want
                    stack.append(b)
                elif val[b] != want:
                    return None
    return np.array(val[:n], int), np.array(val[n:], int)


class MonotoneReachability(_Oracle):
    """Reachable-set box of a system monotone with respect to orthants: two successors at
    opposite corners of the state and disturbance boxes (book Prop. 3.1 in discrete time,
    Prop. 3.2 in continuous time; [meyer2019tira] App. A, Prop. 13). The box is the tight
    one (book, discussion of Prop. 3.1).

    - ``successor(x, u, w) -> (k, n)``: the one-step map :math:`F` (discrete time) or the
      flow over the period with ``w`` held (continuous time, e.g. :func:`ode_flow`;
      monotonicity makes the constant extreme disturbances the extreme ones among all
      signals, Def. 3.2).
    - ``eps`` (n,), ``delta`` (n_w,): the orthants (Assumption 3.1 / 3.2; see
      :func:`orthant_signs`); ``W``: the disturbance box.
    - ``continuous``, ``tau``, ``integration``: continuous time, its period, and the solver
      settings (default: ``successor.integration`` when it has one; a successor with the
      attribute ``exact = True`` is an exact flow, any other carries an uncertified
      integration assumption).
    - ``origin``, ``certified``: where the sign structure comes from and whether it is known
      to hold on the domain (Assumption 3.2 needs it on an invariant state space and over
      the whole period).
    """

    def __init__(
        self,
        successor: Callable,
        eps,
        delta=None,
        W=None,
        *,
        continuous: bool = False,
        tau: float | None = None,
        integration: dict | None = None,
        origin: str = "",
        certified: bool = True,
    ):
        self.successor = successor
        self.eps = np.asarray(eps, int).ravel()
        self.delta = np.zeros(0, int) if delta is None else np.asarray(delta, int).ravel()
        if not np.all(np.isin(self.eps, (0, 1))) or not np.all(np.isin(self.delta, (0, 1))):
            raise ValueError("eps and delta must be 0/1 vectors")
        self.n, self.n_w = self.eps.size, self.delta.size
        self.w_lo, self.w_hi = _box(W, self.n_w)
        self.continuous = bool(continuous)
        self.tau = tau if tau is not None else getattr(successor, "tau", None)
        self.integration = _flow_integration(successor, integration) if continuous else None
        self.origin = origin
        self.certified = bool(certified)
        self.name = "monotone (" + ("continuous" if continuous else "discrete") + " time)"
        self.sources = (CT_MONO, CT_MONO_TIRA) if continuous else (DT_MONO,)

    def box_image(self, lo, hi, u=None):
        """``(ylo, yhi)`` (k, n): componentwise min and max of the successors from the two
        corners :math:`\\underline x(1 - \\varepsilon) + \\overline x\\varepsilon` and
        :math:`\\underline x\\varepsilon + \\overline x(1 - \\varepsilon)` (disturbances
        likewise with :math:`\\delta`), widened by :data:`MARGIN`."""
        lo, hi = _cells(lo, hi, self.n)
        k = lo.shape[0]
        u = _inputs(u, k, 0)
        e, d = self.eps.astype(bool), self.delta.astype(bool)
        a_x, b_x = np.where(e, hi, lo), np.where(e, lo, hi)
        w_lo = np.broadcast_to(self.w_lo, (k, self.n_w))
        w_hi = np.broadcast_to(self.w_hi, (k, self.n_w))
        a_w, b_w = np.where(d, w_hi, w_lo), np.where(d, w_lo, w_hi)
        both = np.asarray(
            self.successor(np.vstack([a_x, b_x]), np.vstack([u, u]), np.vstack([a_w, b_w])),
            float,
        )
        ya, yb = both[:k], both[k:]
        return _widen(np.minimum(ya, yb), np.maximum(ya, yb))

    def assumption(self) -> Assumption:
        """The orthant sign structure (Assumption 3.1 or 3.2), plus the integration in
        continuous time."""
        where = (
            "on an invariant state space X containing the solutions, over [0, tau], for every "
            "w in W"
            if self.continuous
            else "on the boxes used, for every w in W"
        )
        sign = Assumption(
            name="orthant_monotone",
            statement="(-1)^(eps_i + eps_j) dF_i/dx_j >= 0 (i != j"
            + (")" if self.continuous else "; and i = j)")
            + f" and (-1)^(eps_i + delta_k) dF_i/dw_k >= 0 {where}"
            + (f"; from: {self.origin}" if self.origin else ""),
            parameters={"eps": self.eps.tolist(), "delta": self.delta.tolist()},
            certified=self.certified,
            source=self.sources[0],
        )
        parts = [sign]
        if self.continuous and self.integration is not None:
            parts.append(_integration_assumption(self.integration, self.tau))
        return _merge("monotone_reachability", parts, self.sources[0], sign.parameters)


# ------------------------------------------------------------------ mixed monotone


def _bounds_rows(bounds, lo, hi, u) -> JacobianBounds:
    b = bounds(lo, hi, u) if callable(bounds) else bounds
    if not isinstance(b, JacobianBounds):
        raise TypeError("Jacobian bounds must be a JacobianBounds (or a callable returning one)")
    if callable(bounds) and getattr(bounds, "certified", False) and not b.certified:
        raise ValueError(
            "the callable's bounds are marked certified but it returned uncertified "
            "JacobianBounds; set the callable's attribute certified = False"
        )
    return b.batched(lo.shape[0])


class MixedMonotoneReachability(_Oracle):
    """Reachable-set box from a decomposition function built from Jacobian bounds.

    - ``f(x, u, w) -> (k, n)``: the one-step map :math:`F` (discrete time) or the vector
      field (continuous time), for rows.
    - ``bounds``: a :class:`JacobianBounds` that holds on the whole domain, or a callable
      ``bounds(lo, hi, u) -> JacobianBounds`` with one set per row (local bounds). Discrete
      time: the bounds must hold on the box and W. Continuous time: they must hold on the
      whole box :math:`[x(t), \\hat x(t)]` of the embedding system for :math:`t \\in [0,
      \\tau]` (the proof of book Prop. 4.1 applies Prop. 3.2 to the embedding, whose box
      is larger than the reachable set and can leave an invariant X; see the method page),
      as in the book's Sec. 10.2, where the range of :math:`x_3` over the period covers it.
      The callable may carry ``origin`` and ``certified`` (default False) attributes.
    - ``W``: the disturbance box (book's :math:`[\\underline p, \\overline p]`).
    - ``continuous``, ``tau``: continuous time and its period. Discrete time is book Prop.
      4.2 ([meyer2019tira] Prop. 11): the box
      :math:`[g(\\underline x, \\underline w, \\overline x, \\overline w),
      g(\\overline x, \\overline w, \\underline x, \\underline w)]`. Continuous time is book
      Prop. 4.1 ([meyer2019tira] Prop. 6): the state at :math:`\\tau` of
      :math:`(\\dot x, \\dot{\\hat x}) = (g(x, \\underline w, \\hat x, \\overline w),
      g(\\hat x, \\overline w, x, \\underline w))` from :math:`(\\underline x, \\overline x)`
      (every disturbance signal in W is covered).
    - ``X``: continuous time, the box on which ``bounds`` holds; a row whose embedding box
      leaves ``X`` at a check time is answered
      with a box around ``X`` (so a grid builder disables the pair). ``n_checks``: check
      times per period. None: no check (the bounds hold everywhere the solutions go).
    - ``rtol``, ``atol``, ``solver``: integration settings (:func:`scipy.integrate.solve_ivp`).

    The decomposition function (:func:`decomposition_points`) takes the evaluation points of
    [meyer2019tira] eqs. (6), (8) (see the module note on the book's eq. (4.3)).
    """

    def __init__(
        self,
        f: Callable,
        bounds,
        W=None,
        *,
        n_w: int | None = None,
        continuous: bool = False,
        tau: float | None = None,
        X=None,
        n_checks: int = 20,
        rtol: float = 1e-9,
        atol: float = 1e-11,
        solver: str = "RK45",
        name: str = "",
    ):
        self.f = f
        self.bounds = bounds
        if n_w is None:
            if callable(bounds):
                raise ValueError("give n_w with callable bounds")
            n_w = bounds.n_w
        self.n_w = int(n_w)
        self.w_lo, self.w_hi = _box(W, self.n_w)
        self.continuous = bool(continuous)
        if self.continuous and (tau is None or not tau > 0):
            raise ValueError("continuous time needs a period tau > 0")
        self.tau = None if tau is None else float(tau)
        self.X = None if X is None else _box(X, np.size(X.lo if hasattr(X, "lo") else X[0]))
        self.n_checks = int(n_checks)
        self.integration = {"solver": solver, "rtol": rtol, "atol": atol}
        self.name = name or (
            "continuous-time mixed monotonicity"
            if continuous
            else "discrete-time mixed monotonicity"
        )
        self.sources = (
            (CT_MM, CT_MM_TIRA, POINTS, SHIFT) if continuous else (DT_MM, DT_MM_TIRA, POINTS, SHIFT)
        )

    def _points(self, lo, hi, u):
        b = _bounds_rows(self.bounds, lo, hi, u)
        if b.n != lo.shape[1] or b.n_w != self.n_w:
            raise ValueError("Jacobian bounds do not match the state or disturbance dimension")
        ax, hx = decomposition_points(b.x_lo, b.x_hi, skip_diagonal=self.continuous)
        if self.n_w:
            aw, hw = decomposition_points(b.w_lo, b.w_hi)
        else:
            aw = hw = np.zeros((lo.shape[0], lo.shape[1], 0))
        return ax, hx, aw, hw

    def decomposition(self, x, w, x_hat, w_hat, u, points):
        """:math:`g(x, w, \\hat x, \\hat w)` for rows, with ``points`` from the bounds."""
        return _decomposition(self.f, x, w, x_hat, w_hat, u, *points)

    def box_image(self, lo, hi, u=None):
        """``(ylo, yhi)`` (k, n), widened by :data:`MARGIN`."""
        n = np.atleast_2d(np.asarray(lo)).shape[1]
        lo, hi = _cells(lo, hi, n)
        k = lo.shape[0]
        u = _inputs(u, k, 0)
        pts = self._points(lo, hi, u)
        wl = np.broadcast_to(self.w_lo, (k, self.n_w))
        wh = np.broadcast_to(self.w_hi, (k, self.n_w))
        if not self.continuous:
            a = self.decomposition(lo, wl, hi, wh, u, pts)
            b = self.decomposition(hi, wh, lo, wl, u, pts)
            if np.any(a > b + 1e-9 * (1 + np.abs(b))):
                raise ValueError(
                    "the decomposition gave lo > hi: the Jacobian bounds do not hold on this box"
                )
            return _widen(np.minimum(a, b), np.maximum(a, b))
        return self._flow(lo, hi, u, wl, wh, pts)

    def _flow(self, lo, hi, u, wl, wh, pts):
        from scipy.integrate import solve_ivp

        k, n = lo.shape

        def rhs(_t, y):
            Z = y.reshape(k, 2 * n)
            x, xh = Z[:, :n], Z[:, n:]
            d1 = self.decomposition(x, wl, xh, wh, u, pts)
            d2 = self.decomposition(xh, wh, x, wl, u, pts)
            return np.hstack([d1, d2]).ravel()

        t_eval = None
        if self.X is not None:
            t_eval = np.linspace(0.0, self.tau, max(2, self.n_checks + 1))
        sol = solve_ivp(
            rhs,
            (0.0, self.tau),
            np.hstack([lo, hi]).ravel(),
            method=self.integration["solver"],
            rtol=self.integration["rtol"],
            atol=self.integration["atol"],
            t_eval=t_eval,
        )
        if not sol.success:
            raise RuntimeError(f"integration of the embedding failed: {sol.message}")
        Y = sol.y.reshape(k, 2 * n, -1)
        ylo, yhi = Y[:, :n, -1], Y[:, n:, -1]
        ok = np.all(ylo <= yhi + 1e-9 * (1 + np.abs(yhi)), axis=1)
        if self.X is not None:
            Xlo, Xhi = self.X
            s_lo, s_hi = 2 * MARGIN * (1 + np.abs(Xlo)), 2 * MARGIN * (1 + np.abs(Xhi))
            inside = np.all(Y[:, :n, :] >= (Xlo - s_lo)[None, :, None], axis=(1, 2)) & np.all(
                Y[:, n:, :] <= (Xhi + s_hi)[None, :, None], axis=(1, 2)
            )
            ok &= inside
        ylo, yhi = np.minimum(ylo, yhi), np.maximum(ylo, yhi)
        ylo, yhi = _widen(ylo, yhi)
        if np.any(~ok):
            if self.X is None:
                raise ValueError("the embedding inverted a box: the Jacobian bounds do not hold")
            Xlo, Xhi = self.X
            pad = 1.0 + (Xhi - Xlo)
            ylo[~ok], yhi[~ok] = Xlo - pad, Xhi + pad
        return ylo, yhi

    def assumption(self) -> Assumption:
        """The Jacobian bounds (Assumption 4.1 or 4.2), plus the integration in continuous
        time."""
        b = None if callable(self.bounds) else self.bounds
        certified = True if b is None else b.certified
        origin = "" if b is None else b.origin
        if b is None:
            certified = getattr(self.bounds, "certified", False)
            origin = getattr(self.bounds, "origin", "")
        where = (
            "for all states of the box [x(t), x_hat(t)] of the embedding system for t in "
            "[0, tau] (stronger than the sources' invariant X: the embedding box can leave "
            "X; checked against X at the integration's check times when X is given), every "
            "w in W (diagonal of dF/dx unconstrained)"
            if self.continuous
            else "on the box and every w in W"
        )
        local = callable(self.bounds)
        bounds = Assumption(
            name="jacobian_bounds",
            statement=f"dF/dx and dF/dw lie in the given bounds {where}"
            + ("; bounds per box (local)" if callable(self.bounds) else "")
            + (f"; from: {origin}" if origin else ""),
            parameters={"n_w": self.n_w}
            if b is None
            else {"J_x": [b.x_lo.tolist(), b.x_hi.tolist()], "n_w": self.n_w},
            certified=bool(certified),
            source=self.sources[0],
            # global bounds: the sources' proof with X = R^n; local bounds or bounds on X
            # checked against the embedding box: R-0037 (new, reviewed)
            results=("R-0037",) if self.continuous and (local or self.X is not None) else (),
        )
        parts = [bounds]
        if self.continuous:
            parts.append(_integration_assumption(self.integration, self.tau))
        return _merge("mixed_monotone_reachability", parts, self.sources[0], {"n_w": self.n_w})


# ------------------------------------------------------------------ sampled data


class SampledDataMixedMonotone(_Oracle):
    """Discrete-time mixed monotonicity of the sampled flow with sensitivity bounds (book
    Prop. 5.1; [meyer2019tira] Prop. 9; [meyer2018sampled]).

    - ``flow(x, u, w) -> (k, n)``: the state at :math:`\\tau` from ``x`` with ``u`` and ``w``
      **constant** over the period (the method needs constant inputs, book Sec. 5.1), e.g.
      :func:`ode_flow`.
    - ``sensitivity``: :class:`JacobianBounds` of :math:`S_x = \\partial\\Phi/\\partial x_0`
      and :math:`S_w = \\partial\\Phi/\\partial w` at :math:`\\tau` over the boxes (Assumption
      5.1; [meyer2019tira] Assumption 8), or a callable ``(lo, hi, u) -> JacobianBounds`` per
      row; from :func:`sensitivity_bounds_interval` (sound) or
      :func:`sensitivity_bounds_sampled` (not a bound).
    - ``W``: the box of constant disturbances; ``n_w`` with callable bounds.
    """

    def __init__(self, flow: Callable, sensitivity, W=None, *, n_w: int | None = None, tau=None):
        self.flow = flow
        self.sensitivity = sensitivity
        if n_w is None:
            if callable(sensitivity):
                raise ValueError("give n_w with callable sensitivity bounds")
            n_w = sensitivity.n_w
        self.n_w = int(n_w)
        self.w_lo, self.w_hi = _box(W, self.n_w)
        self.tau = tau if tau is not None else getattr(flow, "tau", None)
        self.integration = _flow_integration(flow)
        self.name = "sampled-data mixed monotonicity"
        self.sources = (SD_MM, SD_MM_TIRA, POINTS, SHIFT)
        self._dt = MixedMonotoneReachability(flow, sensitivity, W, n_w=self.n_w)

    def box_image(self, lo, hi, u=None):
        """``(ylo, yhi)`` (k, n): two evaluations of the decomposition function of the
        sampled flow (book eqs. (5.3)-(5.4), Prop. 5.1), widened by :data:`MARGIN`."""
        return self._dt.box_image(lo, hi, u)

    def assumption(self) -> Assumption:
        """The sensitivity bounds (Assumption 5.1), constant inputs, and the integration."""
        s = None if callable(self.sensitivity) else self.sensitivity
        certified = getattr(self.sensitivity, "certified", False) if s is None else s.certified
        origin = getattr(self.sensitivity, "origin", "") if s is None else s.origin
        sens = Assumption(
            name="sensitivity_bounds",
            statement="the sensitivities dPhi(tau)/dx0 and dPhi(tau)/dw lie in the given "
            "bounds for every initial state of the box and every constant w in W; the "
            "disturbance is constant over each period" + (f"; from: {origin}" if origin else ""),
            origin="given" if certified else "estimated",
            parameters={"n_w": self.n_w},
            certified=bool(certified),
            source=SD_MM,
        )
        parts = [sens]
        if self.integration is not None:
            parts.append(_integration_assumption(self.integration, self.tau))
        return _merge("sampled_data_mixed_monotone", parts, SD_MM, {"n_w": self.n_w})


def _interval_power_series(A_lo, A_hi, tau: float, order: int | None):
    """Book Prop. 2.2 with :math:`X_0 = \\{I\\}`, :math:`B = \\{0\\}`: an interval
    enclosure of every :math:`\\Phi(\\tau)` with :math:`\\dot\\Phi = A(t)\\Phi`,
    :math:`\\Phi(0) = I`, :math:`A(t) \\in [A]`; returns ``(lo, hi, r)``."""
    from ..numerics.interval import Interval

    n = A_lo.shape[0]
    norm = float(np.max(np.sum(np.maximum(np.abs(A_lo), np.abs(A_hi)), axis=1)))
    nt = norm * tau
    r_min = max(0, math.floor(nt - 2) + 1)  # smallest integer r > ||A|| tau - 2

    def rem(r):
        if nt <= 0:
            return 0.0
        # log space: nt^(r+1) / (r+1)! overflows floats for large nt or r
        return math.exp((r + 1) * math.log(nt) - math.lgamma(r + 2)) * (r + 2) / (r + 2 - nt)

    if order is None:  # ddma's default: the smallest valid r whose remainder is below 1e-12
        r = r_min
        while rem(r) > 1e-12 and r < r_min + 200:
            r += 1
    else:
        r = int(order)
    if r < r_min:
        raise ValueError(f"the Taylor order must exceed ||A|| tau - 2 = {nt - 2:.3g}")
    A = Interval(A_lo * tau, A_hi * tau)
    term = Interval(np.eye(n))
    S = Interval(np.eye(n))
    for i in range(1, r + 1):
        term = (term @ A) * (1.0 / i)
        S = S + term
    # remainder C1(tau) = [-1, 1] (||A|| tau)^(r+1) / (r+1)! * (r+2) / (r+2 - ||A|| tau)
    e = rem(r)
    return S.lo - e, S.hi + e, r


def sensitivity_bounds_interval(
    J: JacobianBounds, tau: float, *, order: int | None = None
) -> JacobianBounds:
    """Sound bounds on the sensitivity matrices at :math:`\\tau` from Jacobian bounds of the
    vector field (book Assumption 5.2, Prop. 5.2, from Prop. 2.2): the sensitivity system
    :math:`\\dot S = J(t) S`, :math:`S(0) = I` (eq. (5.5)) is linear with :math:`J(t)` in
    the interval matrix, so a truncated Taylor series of the interval matrix exponential
    plus the remainder :math:`C_1(\\tau)` encloses :math:`S(\\tau)`, with Taylor order
    :math:`r > \\|J\\|_\\infty \\tau - 2` (``order``; default: the smallest such r whose
    remainder is at most 1e-12, a choice of ddma; any valid r keeps the enclosure).

    ``J``: bounds on :math:`\\partial f/\\partial x` (finite, diagonal included) and
    :math:`\\partial f/\\partial w` on an invariant state space, for constant disturbances;
    the disturbance is treated as extra states with :math:`\\dot w = 0` (book Sec. 5.1), so
    the result bounds :math:`\\partial\\Phi/\\partial x_0` and :math:`\\partial\\Phi/\\partial w`.
    """
    if J.x_lo.ndim != 2:
        raise ValueError("sensitivity_bounds_interval needs one set of bounds (n, n)")
    n, n_w = J.n, J.n_w
    for a in (J.x_lo, J.x_hi, J.w_lo, J.w_hi):
        if a is not None and not np.all(np.isfinite(a)):
            raise ValueError("interval analysis of the sensitivity needs finite Jacobian bounds")
    m = n + n_w
    A_lo, A_hi = np.zeros((m, m)), np.zeros((m, m))
    A_lo[:n, :n], A_hi[:n, :n] = J.x_lo, J.x_hi
    if n_w:
        A_lo[:n, n:], A_hi[:n, n:] = J.w_lo, J.w_hi
    lo, hi, r = _interval_power_series(A_lo, A_hi, float(tau), order)
    return JacobianBounds(
        lo[:n, :n],
        hi[:n, :n],
        lo[:n, n:] if n_w else None,
        hi[:n, n:] if n_w else None,
        origin=f"interval analysis of the sensitivity system (book Prop. 5.2, Taylor order {r})"
        + (f" from Jacobian bounds: {J.origin}" if J.origin else ""),
        certified=J.certified,
    )


def sensitivity_bounds_sampled(
    flow: Callable,
    lo,
    hi,
    u=None,
    W=None,
    *,
    n_w: int | None = None,
    n_samples: int = 100,
    step: float = 1e-6,
    rng=None,
) -> JacobianBounds:
    """Sensitivity bounds from samples (book Sec. 5.3, eq. (5.6)): the componentwise
    min and max of :math:`\\partial\\Phi/\\partial(x_0, w)` (central finite differences
    with relative ``step``) at ``n_samples`` uniform random points of the box
    ``[lo, hi] x W`` plus its corners, for one input point ``u``. **Not an
    over-approximation** of the set of sensitivities (the book says so, Sec. 5.3), so the
    bounds are marked uncertified and estimated; the book's optional falsification step is
    not implemented. ``n_w``: default the length of ``W`` (0 without ``W``). The corners
    are added only up to ``MAX_CORNER_DIM`` = 12 dimensions of the box (2^12 corners)."""
    rng = np.random.default_rng(rng)
    lo = np.asarray(lo, float).ravel()
    hi = np.asarray(hi, float).ravel()
    n = lo.size
    if n_w is None:
        n_w = 0 if W is None else np.size(W.lo if hasattr(W, "lo") else W[0])
    w_lo, w_hi = _box(W, n_w)
    zlo, zhi = np.concatenate([lo, w_lo]), np.concatenate([hi, w_hi])
    m = n + n_w
    random = zlo + (zhi - zlo) * rng.random((n_samples, m))
    if m <= MAX_CORNER_DIM:
        corners = (
            np.array(np.meshgrid(*[[a, b] for a, b in zip(zlo, zhi)], indexing="ij"))
            .reshape(m, -1)
            .T
        )
        pts = np.vstack([corners, random])
    else:
        pts = random
    p = pts.shape[0]
    h = step * (1 + np.abs(pts))
    E = np.eye(m)
    plus = (pts[:, None, :] + h[:, :, None] * E[None]).reshape(p * m, m)
    minus = (pts[:, None, :] - h[:, :, None] * E[None]).reshape(p * m, m)
    Z = np.vstack([plus, minus])
    uu = (
        np.zeros((Z.shape[0], 0))
        if u is None
        else np.broadcast_to(np.asarray(u, float).reshape(1, -1), (Z.shape[0], np.size(u)))
    )
    Y = np.asarray(flow(Z[:, :n], uu, Z[:, n:]), float)
    Yp, Ym = Y[: p * m].reshape(p, m, n), Y[p * m :].reshape(p, m, n)
    S = (Yp - Ym) / (2 * h[:, :, None])  # (p, m [column j], n [row i])
    S = np.transpose(S, (0, 2, 1))  # (p, n, m)
    s_lo, s_hi = S.min(axis=0), S.max(axis=0)
    return JacobianBounds(
        s_lo[:, :n],
        s_hi[:, :n],
        s_lo[:, n:] if n_w else None,
        s_hi[:, n:] if n_w else None,
        origin=f"sampled sensitivities at {p} points (book Sec. 5.3; not a bound)",
        certified=False,
    )


# ------------------------------------------------------------------ growth bound


class GrowthBoundReachability(_Oracle):
    """Centre successor plus or minus a growth bound (book Sec. 6.1, 6.3; [meyer2019tira]
    Prop. 4): :math:`[\\Phi(\\tau; x^*, w^*) - G, \\Phi(\\tau; x^*, w^*) + G]` with
    :math:`G = \\beta(\\text{half-widths}, u)`.

    - ``flow(x, u, w)``: the flow over the period with ``u``, ``w`` constant (e.g.
      :func:`ode_flow`); evaluated at the centres of the box and of W.
    - ``growth_bound``: :math:`\\beta(r, u) \\to (n,)` covering every disturbance signal in
      W, e.g. :class:`ddma.methods.symbolic.LipschitzGrowthBound` (Thm. VIII.5 of
      [reissig2017feedback], which is [meyer2019tira] eq. (4) with the contraction matrix of
      Assumption 3, for an additive disturbance with half-widths ``w_bar``).
    """

    def __init__(self, flow: Callable, growth_bound: Callable, W=None, *, n_w: int = 0, tau=None):
        self.flow = flow
        self.growth_bound = growth_bound
        self.n_w = int(n_w)
        self.w_lo, self.w_hi = _box(W, self.n_w)
        self.tau = tau if tau is not None else getattr(flow, "tau", None)
        self.integration = _flow_integration(flow)
        self.name = "growth bound"
        self.sources = (GROWTH, GROWTH_TIRA, Citation("reissig2017feedback", "Thm. VIII.5"))

    def box_image(self, lo, hi, u=None):
        """``(ylo, yhi)`` (k, n), widened by :data:`MARGIN`."""
        n = np.atleast_2d(np.asarray(lo)).shape[1]
        lo, hi = _cells(lo, hi, n)
        k = lo.shape[0]
        u = _inputs(u, k, 0)
        c = (lo + hi) / 2
        wc = np.broadcast_to((self.w_lo + self.w_hi) / 2, (k, self.n_w))
        y = np.asarray(self.flow(c, u, wc), float)
        r = (hi - lo) / 2
        G = np.array(
            [self.growth_bound(r[i], u[i] if u.shape[1] else None) for i in range(k)], float
        )
        return _widen(y - G, y + G)

    def assumption(self) -> Assumption:
        """The growth bound's hypothesis, plus the integration."""
        make = getattr(self.growth_bound, "assumption", None)
        gb = (
            make()
            if callable(make)
            else Assumption(
                name="growth_bound",
                statement="beta(r, u) bounds |Phi(tau; x0, u, w) - Phi(tau; x*, u, w*)| for "
                "|x0 - x*| <= r and every disturbance signal in W ([meyer2019tira] eq. (4), "
                "Prop. 4)",
                certified=False,
            )
        )
        parts = [gb]
        if self.integration is not None:
            parts.append(_integration_assumption(self.integration, self.tau))
        return _merge("growth_bound_reachability", parts, GROWTH)


# ------------------------------------------------------------------ hub


def select_method(
    continuous: bool,
    *,
    contraction: bool = False,
    jacobian_bounds: bool = False,
) -> str:
    """The method TIRA's hub function picks when the user names none ([meyer2019tira],
    Algorithm 1): in continuous time the growth bound if a contraction matrix is given
    (Assumption 3), else continuous-time mixed monotonicity if Jacobian bounds are given
    (Assumption 5), else sampled-data mixed monotonicity with sampled sensitivity bounds;
    in discrete time, mixed monotonicity from Jacobian bounds (Assumption 10). Returns one
    of ``"growth_bound"``, ``"ct_mixed_monotone"``, ``"sampled_data_sampling"``,
    ``"dt_mixed_monotone"``; raises ``ValueError`` in discrete time without bounds."""
    if continuous:
        if contraction:
            return "growth_bound"
        if jacobian_bounds:
            return "ct_mixed_monotone"
        return "sampled_data_sampling"
    if jacobian_bounds:
        return "dt_mixed_monotone"
    raise ValueError("discrete time needs Jacobian bounds (Assumption 10)")


# the Guarantee/ModelContainment imports are part of the public surface of the oracles
_ = (Guarantee, ModelContainment)
