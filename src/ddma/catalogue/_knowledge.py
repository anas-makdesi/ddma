"""Prior knowledge that methods need and the benchmark records do not hold yet.

Monotonicity signs, Jacobian bounds and the disturbance in state units are assumptions of
the methods, not part of a system. Until the core records of roadmap M1 carry assumptions,
they are kept here, per entry, each with where it comes from. Values derived from the
equations of an entry (rather than printed in the source) say so.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FlowBounds:
    """Bounds on the time-``tau`` flow of a sampled continuous-time entry (the
    assumptions of growth-bound methods, e.g. [ajeleye2023datadriven], Eq. (7)).

    - ``L_x``, ``L_w``: |xi(x, u, w1) - xi(x', u, w2)|_inf <= L_x |x - x'|_inf + L_w
      sup_t |w1(t) - w2(t)|_inf for the sampled successor xi (per input u).
    - ``w_bar``: half-width of the disturbance as it enters the vector field additively,
      dx/dt = f(x, u) + w with w in c + [-w_bar, w_bar] (length n_x; 0 where none enters).
    - ``tau``: the sampling period the bounds hold for.
    - ``origin``: where the values come from; ``certified``: whether they are known to
      hold (False for estimated values).
    """

    L_x: float
    L_w: float
    w_bar: np.ndarray
    tau: float
    origin: str = ""
    certified: bool = True


@dataclass(frozen=True)
class PartlyKnown:
    """A map whose affine part is known: :math:`x^+ = Ax + Bu + c + d(x) + w`, with
    :math:`d_i` unknown for some coordinates only (the system class of
    [hashimoto2022learning]).

    ``residuals``: per unknown part ``(output, features, kernel, lengthscale, norm_bound)``:
    the coordinate i, the state coordinates :math:`d_i` depends on, and a bound on its norm in
    the function space (RKHS) of that kernel with variance 1 on the entry's state set.
    """

    A: np.ndarray
    B: np.ndarray
    c: np.ndarray
    residuals: tuple


@dataclass(frozen=True)
class WholeMap:
    """What a method may know that learns every coordinate of the map from data (the setting of
    [skovbekk2025formal]): on X x U, each :math:`f_i - c_i` is within ``misfit[i]`` of a function
    whose norm in the function space of the squared exponential kernel with variance 1 and these
    length scales is at most ``norm_bound[i]``. No linear map lies in that space itself (R-0124,
    item 2)."""

    lengthscale: tuple
    centre: tuple
    norm_bound: tuple
    misfit: tuple


def _polynomial_residual(output, feature, coefficients, X, lengthscale=1.0, margin=1.5):
    """One entry of :attr:`PartlyKnown.residuals` for a polynomial of one state coordinate: the
    Matern 3/2 kernel and ``margin`` times the exact norm on the coordinate's range (R-0123,
    item 4). The source works with 1.2 times its estimate of the norm."""
    from ..numerics.rkhs_regression import RadialKernel, polynomial_rkhs_norm

    kernel = RadialKernel("matern32", lengthscale)
    norm = polynomial_rkhs_norm(coefficients, X.lo[feature], X.hi[feature], kernel)
    return (output, (feature,), "matern32", lengthscale, margin * norm)


@dataclass(frozen=True)
class Knowledge:
    """Assumptions about one benchmark, as methods use them.

    - ``signs``: ``(n_out, n_in)`` monotonicity signs (+1 increasing, -1 decreasing, 0 no
      dependence) of the unknown map in its inputs ``z = (x, u)``, per output (a mixed
      pattern is covered by the change of variables of R-0019); ``None`` if no sign
      pattern is known.
    - ``J_lo``, ``J_hi``: ``(n_out, n_in)`` bounds on the partial derivatives in ``z``.
    - ``w_lo``, ``w_hi``: additive disturbance in output (state) units.
    - ``features``: per output, the coordinates of ``z`` it depends on (``None``: all).
    - ``origin``: where the values come from.
    - ``excluded``: why methods that need knowledge must not run on the entry even though
      it has the structure they need (empty: not excluded).
    - ``flow``: :class:`FlowBounds` of a sampled continuous-time entry (``None``: none
      known).
    - ``growth_bound``: a componentwise growth bound of the sampled flow,
      ``growth_bound(r, u) -> (n_x,)``: every successor xi(x, u, w) with
      ``|x - c| <= r`` (componentwise) and w in W lies within ``growth_bound(r, u)`` of
      the successor of c with w the centre of W, componentwise (Reissig et al. 2017, Def.
      VIII.2 with W = [-w_bar, w_bar] after shifting f by the centre of W [elementary]);
      ``None``: none known.
    - ``network``: the entry as a network of subsystems (the form of
      :mod:`ddma.methods.compositional`): a mapping with ``subsystems`` (per subsystem the
      continuous-time matrices ``A, B, C1, C2, D``), ``coupling`` (the coupling matrix of the
      internal signals), ``groups`` (state dimension of each subsystem, in state order) and
      optional ``abstract_input_bound``; or, for a linear system that is only split into parts,
      ``components`` and ``inputs`` (one tuple of state and of input indices per part, for
      :mod:`ddma.methods.contract_search`); ``None``: no network structure declared.
    - ``state_order``, ``input_order``: an order for which the unknown map is monotone, as
      :class:`ddma.core.OrderCone` records (``state_order`` on the states, ``input_order``
      on the inputs, both in the original coordinates): f(x, u) <= f(x', u') in the state
      order whenever x <= x' and u <= u' in the two orders. Any cone may be declared; a
      method states which kinds it can use (``None``: no such order declared; the orthant
      orders of ``signs`` are not repeated here).
    - ``offset``: the constant c of a linear entry x+ = A x + B u + E w + c when it is not
      zero (``None`` otherwise): a method that assumes f(0, 0) = 0 must refuse such an entry.
    - ``polynomial_degree``: a bound on the total degree of the unknown map as a polynomial in
      z = (x, u), on all of its domain (``None``: not known to be a polynomial; an entry with
      a saturation or a clipped state is not one). The disturbance must enter additively, as
      ``w_lo``, ``w_hi`` say. It is not in the store's keys (see ``__repr__``): when a
      declared degree changes, raise the version of the recipes that read it
      (:mod:`ddma.methods.matrix_zonotope_nonlinear_recipe`).
    - ``partly_known``: the entry's affine part and what is known about the rest
      (:class:`PartlyKnown`; ``None``: not declared). Like ``polynomial_degree`` it is not in
      the store's keys: raise the version of the recipes that read it when it changes
      (:mod:`ddma.methods.gp_abstraction_recipe`).
    - ``whole_map``: what is known about the entry's map as a whole (:class:`WholeMap`; ``None``:
      not declared). Not in the store's keys either; read by
      :mod:`ddma.methods.gp_verification_recipe`.
    - ``periodic``: state axes on which the unknown map is periodic, ``{axis: period}``
      (e.g. a heading angle: ``{2: 2 pi}``); the entry's state set spans one period on
      such an axis, and a state outside it stands for the same state shifted by whole
      periods. ``None``: none declared.
    """

    signs: np.ndarray | None = None
    J_lo: np.ndarray | None = None
    J_hi: np.ndarray | None = None
    w_lo: np.ndarray | None = None
    w_hi: np.ndarray | None = None
    features: tuple[tuple[int, ...], ...] | None = None
    origin: str = ""
    excluded: str = ""
    flow: FlowBounds | None = None
    growth_bound: Callable | None = None
    network: Any = None
    state_order: Any = None
    input_order: Any = None
    periodic: Any = None
    offset: np.ndarray | None = None
    polynomial_degree: int | None = None
    partly_known: PartlyKnown | None = None
    whole_map: WholeMap | None = None

    def __repr__(self) -> str:
        """The dataclass repr without ``offset``, ``polynomial_degree``, ``partly_known`` and
        ``whole_map`` (part of the entry's system, and leaving them out keeps stored runs
        valid), with the fields added after the result store's keys were fixed
        (``state_order``, ``input_order``, ``periodic``) shown only when set, so that stored
        runs of entries without them stay valid; an order is shown with its facets or
        generators (the repr of :class:`ddma.core.OrderCone` names only its kind)."""
        parts = []
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name in ("offset", "polynomial_degree", "partly_known", "whole_map"):
                continue
            if f.name in _LATER_FIELDS:
                if v is None:
                    continue
                if f.name == "periodic":
                    parts.append(f"periodic={ {int(k): float(p) for k, p in v.items()}!r}")
                    continue
                cone = v
                if cone.facets is not None:
                    text = f"facets={np.asarray(cone.facets).tolist()!r}"
                elif cone.generators is not None:
                    text = f"generators={np.asarray(cone.generators).tolist()!r}"
                else:
                    text = f"name={cone.name!r}"
                parts.append(f"{f.name}=OrderCone({cone.kind}, {text})")
                continue
            parts.append(f"{f.name}={v!r}")
        return f"Knowledge({', '.join(parts)})"


_LATER_FIELDS = ("state_order", "input_order", "periodic")


def _scalar_map_tac(b):
    # F(z) = 2 (sin z1 + sin z2 + z1 + z2) + w: dF/dz_j = 2 (cos z_j + 1) in [0, 4]
    return Knowledge(
        signs=np.array([[1, 1]]),
        J_lo=np.array([[0.0, 0.0]]),
        J_hi=np.array([[4.0, 4.0]]),
        w_lo=b.noise.process.lo,
        w_hi=b.noise.process.hi,
        origin="signs: setup of the entry (TAC 2024, Sec. V-A); Jacobian bounds derived from "
        "eq. (37): 2 (cos z_j + 1) in [0, 4]",
    )


def _scalar_map_thesis(b):
    return Knowledge(
        J_lo=np.array([b.setup["J_lo"]], float),
        J_hi=np.array([b.setup["J_hi"]], float),
        w_lo=b.noise.process.lo,
        w_hi=b.noise.process.hi,
        origin="setup of the entry (thesis Sec. 3.4, eq. (3.36))",
    )


def _acc2d_l4dc(b):
    # d+ = d + (v - v_c) T0,  v+ = v + (u - (f0 + f1 v + f2 v^2) / M) T0, on X x U
    p = b.setup["parameters"]
    T0, M, f1, f2 = p["T0"], p["M"], p["f1"], p["f2"]
    v_lo, v_hi = b.sets["X"].lo[1], b.sets["X"].hi[1]
    dv_lo = 1 - T0 * (f1 + 2 * f2 * v_hi) / M
    dv_hi = 1 - T0 * (f1 + 2 * f2 * v_lo) / M
    J_lo = np.array([[1.0, T0, 0.0], [0.0, dv_lo, T0]])
    J_hi = np.array([[1.0, T0, 0.0], [0.0, dv_hi, T0]])
    return Knowledge(
        signs=np.ones((2, 3), int),
        J_lo=J_lo,
        J_hi=J_hi,
        w_lo=np.zeros(2),
        w_hi=np.zeros(2),
        polynomial_degree=2,
        partly_known=PartlyKnown(  # the friction is unknown
            np.array([[1.0, T0], [0.0, 1.0]]),
            np.array([[0.0], [T0]]),
            np.array([-p["v_c"] * T0, 0.0]),
            (_polynomial_residual(1, 1, [-T0 * q / M for q in (p["f0"], f1, f2)], b.sets["X"]),),
        ),
        whole_map=WholeMap(  # rkhs_approximation, norms times 1.5 (tests/test_gp_verification.py)
            (50.0, 5.0, 19.64), (20.0, 19.98169241), (153.0, 16.4), (1.4e-3, 1.7e-4)
        ),
        origin="derived from eq. (4) of L4DC 2021 on X x U (no disturbance); all partial "
        "derivatives are >= 0 there, so the map is increasing in (d, v, u)",
    )


def _lorenz_tac(b):
    # eq. (40), read with sigma (y - x); partial derivatives on X = [-10, 10]^3
    p = b.setup["parameters"]
    s, beta, rho, T0 = p["sigma"], p["beta"], p["rho"], p["T0"]
    X = b.sets["X"]
    xm = float(np.max(np.abs([X.lo[0], X.hi[0]])))
    ym = float(np.max(np.abs([X.lo[1], X.hi[1]])))
    z_lo, z_hi = X.lo[2], X.hi[2]
    J_lo = np.array(
        [
            [1 - s * T0, s * T0, 0.0, 0.0],
            [(rho - z_hi) * T0, 1 - T0, -xm * T0, T0],
            [-ym * T0, -xm * T0, 1 - beta * T0, 0.0],
        ]
    )
    J_hi = np.array(
        [
            [1 - s * T0, s * T0, 0.0, 0.0],
            [(rho - z_lo) * T0, 1 - T0, xm * T0, T0],
            [ym * T0, xm * T0, 1 - beta * T0, 0.0],
        ]
    )
    W = b.noise.process
    return Knowledge(
        J_lo=J_lo,
        J_hi=J_hi,
        w_lo=W.lo * T0,
        w_hi=W.hi * T0,
        features=((0, 1), (0, 1, 2, 3), (0, 1, 2)),
        polynomial_degree=2,
        origin="derived from eq. (40) of TAC 2024 on X x U (the paper prints these 'true' "
        "bounds rounded, Sec. V-C); disturbance w T0 in state units",
    )


def _lotka_volterra_2d(b):
    # derivative bounds of the entry's setup (Sec. 7.1 of the embeddings paper): for
    # lotka_volterra_2d the printed ones, exact on X for the printed model (dt = 1):
    # df_i/dx_i = 2 - 2.4 x_i - 0.2 x_j, df_i/dx_j = -0.2 x_i; for lotka_volterra_2d_euler
    # the exact ranges of the model the code ran (dt = 0.1), df_i/du_i = dt
    d = b.setup["derivative_bounds"]
    lo_ii, hi_ii = d["dfi_dxi"]
    lo_ij, hi_ij = d["dfi_dxj"]
    Jx_lo = np.array([[lo_ii, lo_ij], [lo_ij, lo_ii]])
    Jx_hi = np.array([[hi_ii, hi_ij], [hi_ij, hi_ii]])
    Ju = d["dfi_dui"] * np.eye(2)
    return Knowledge(
        J_lo=np.hstack([Jx_lo, Ju]),
        J_hi=np.hstack([Jx_hi, Ju]),
        w_lo=np.zeros(2),
        w_hi=np.zeros(2),
        polynomial_degree=2,
        origin=f"setup of the entry {b.id} ([makdesi2026embeddings], Sec. 7.1); checked "
        "against the entry's equations on X",
    )


def _chain(b):
    # derivative bounds printed in Sec. 7.2 of the embeddings paper (entry setup):
    # df_i/dx_i = 0.5, df_i/dx_{i-1} = 0.1 cos(x_{i-1}) and df_i/dx_{i+1} = -0.1 sin(x_{i+1})
    # in [-0.1, 0.1], df_i/du_i = 1. The ring (nonlinear_chain_10d) has the wrap-around
    # entries (1, N) and (N, 1); the open chain the code ran (nonlinear_chain_10d_open) has not.
    d = b.setup["derivative_bounds"]
    n = b.setup["N"]
    ring = b.setup["boundary"] == "ring"  # "open": x_0 = x_{N+1} = 0, no wrap-around
    Jx_lo, Jx_hi = d["dfi_dxi"] * np.eye(n), d["dfi_dxi"] * np.eye(n)
    for i in range(n):
        for j, (lo, hi) in ((i - 1, d["dfi_dxim1"]), (i + 1, d["dfi_dxip1"])):
            if 0 <= j < n or ring:
                Jx_lo[i, j % n], Jx_hi[i, j % n] = lo, hi
    Ju = d["dfi_dui"] * np.eye(n)
    return Knowledge(
        J_lo=np.hstack([Jx_lo, Ju]),
        J_hi=np.hstack([Jx_hi, Ju]),
        w_lo=np.zeros(n),
        w_hi=np.zeros(n),
        origin=f"setup of the entry {b.id} ([makdesi2026embeddings], Sec. 7.2); checked "
        "against the entry's equations on X",
    )


def _acc_force_ifac(b):
    return Knowledge(
        excluded="nothing is certified for the stated leader-force range (erratum on the "
        "entry: the leader force is not an additive disturbance in state units, and the "
        "run used a placeholder W); no prior knowledge is registered until the author "
        "decides between a corrigendum and another example",
        origin="notes of the entry acc_force_ifac",
    )


def _vehicle_ct_saoud(b):
    # the sampled model of the entry (vehicle_saoud.discretize_2d, explicit Euler steps of
    # length delta, v projected onto v >= 0) over z = (h, v, u); see its docstring for the
    # slopes per step: v -> max(v + delta (u - f0 - f2 v^2) / m, 0) has slope in [0, 1] in v
    # and in [0, delta / m] in u, and h gains delta (d - v) per step. Summing over the
    # tau / delta steps: dv+/dv in [0, 1], dv+/du in [0, tau / m], dh+/dh = 1,
    # dh+/dv in [-tau, 0], dh+/du in [-tau^2 / (2 m), 0]; d adds tau d to h.
    period = getattr(b.system.time, "period", None)
    if period is None or "sampled" not in b.tags:
        return Knowledge(origin="continuous-time entry: knowledge is for its sampled model")
    if "discretize_2d" not in str(b.setup.get("sampled", {}).get("sampler", "")):
        return Knowledge(origin="derived for the sampler vehicle_saoud.discretize_2d only")
    tau = float(period)
    m = float(b.setup["parameters"]["M"])
    D = b.noise.process  # leader velocity d
    J_lo = np.array([[1.0, -tau, -(tau**2) / (2 * m)], [0.0, 0.0, 0.0]])
    J_hi = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, tau / m]])
    w_half = float(D.hi[0] - D.lo[0]) / 2
    return Knowledge(
        signs=np.array([[1, -1, -1], [0, 1, 1]]),
        J_lo=J_lo,
        J_hi=J_hi,
        w_lo=np.array([tau * D.lo[0], 0.0]),
        w_hi=np.array([tau * D.hi[0], 0.0]),
        flow=FlowBounds(
            L_x=1.0 + tau,
            L_w=tau,
            w_bar=np.array([w_half, 0.0]),
            tau=tau,
            origin="derived from the sampled model of the entry (Euler steps with v >= 0): "
            "|v+ - v'+| <= |v - v'| and |h+ - h'+| <= |h - h'| + tau |v - v'| + tau |d - d'|",
        ),
        origin="derived from the entry's sampled model (vehicle_saoud.discretize_2d, Euler "
        "steps with v projected onto v >= 0) [elementary]: monotone with signs (h+ up in h, "
        "down in v and u; v+ up in v and u), Jacobian bounds summed over the steps; the "
        "leader velocity adds tau d to h (exact for any d(t) in [0, v_max], since only its "
        "mean over the period enters)",
    )


def _vehicle_maze(b):
    # bicycle model of [reissig2017feedback], Sec. IX-A, plus an additive disturbance w held
    # constant over the period (the harness's sampler). For two solutions with the same u:
    # e3' = dw3, so |e3(t)| <= |e3(0)| + t |dw3|; f1, f2 depend on x only through x3, with
    # |df_i/dx3| <= L13(u) = |u1| sqrt(tan(u2)^2/4 + 1) (Sec. IX-A), so
    # |e_i(tau)| <= |e_i(0)| + tau L13 |e3(0)| + tau |dw_i| + L13 tau^2/2 |dw3| (i = 1, 2).
    # In the infinity norm: L_x = 1 + tau Lbar, L_w = tau + Lbar tau^2 / 2, Lbar = max over
    # U = [-1, 1]^2 of L13 = sqrt(tan(1)^2/4 + 1) [elementary].
    period = getattr(b.system.time, "period", None)
    if period is None or "sampled" not in b.tags:
        return Knowledge(origin="continuous-time entry: knowledge is for its sampled model")
    tau = float(period)
    U = b.sets["U"]
    u1 = float(np.max(np.abs([U.lo[0], U.hi[0]])))
    u2 = float(np.max(np.abs([U.lo[1], U.hi[1]])))
    l_bar = u1 * np.sqrt(np.tan(u2) ** 2 / 4 + 1)
    W = b.noise.process
    w_bar = (np.asarray(W.hi, float) - np.asarray(W.lo, float)) / 2

    def lipschitz(u):
        # L(u) of Sec. IX-A: L13 = L23 = |u1| sqrt(tan(u2)^2/4 + 1), all other entries 0
        lu = abs(u[0]) * np.sqrt(np.tan(u[1]) ** 2 / 4 + 1)
        return np.array([[0.0, 0.0, lu], [0.0, 0.0, lu], [0.0, 0.0, 0.0]])

    from ..methods.symbolic import LipschitzGrowthBound

    # Thm. VIII.5 of the source (W = [-w_bar, w_bar] after shifting f by the centre of W)
    growth_bound = LipschitzGrowthBound(
        lipschitz,
        tau,
        w_bar,
        origin="Reissig et al. 2017, Sec. IX-A (|D_3 f_1|, |D_3 f_2| <= L13(u), all other "
        "partial derivatives of f in x vanish)",
    )

    # the derivation needs |w_i| <= bound, so use the largest modulus (W need not be symmetric)
    w_abs = np.maximum(np.abs(np.asarray(W.lo, float)), np.abs(np.asarray(W.hi, float)))
    J_lo, J_hi, d_bar = vehicle_jacobian_bounds(tau, u1, u2, w_abs)
    return Knowledge(
        J_lo=J_lo,
        J_hi=J_hi,
        w_lo=-d_bar,
        w_hi=d_bar,
        # x1+ does not depend on x2, x2+ not on x1, x3+ only on (x3, u) (exact solution)
        features=((0, 2, 3, 4), (1, 2, 3, 4), (2, 3, 4)),
        growth_bound=growth_bound,
        flow=FlowBounds(
            L_x=1.0 + tau * l_bar,
            L_w=tau + l_bar * tau**2 / 2,
            w_bar=w_bar,
            tau=tau,
            origin="derived from the vector field of the entry (Reissig et al. 2017, Sec. "
            "IX-A: |df/dx3| <= L13(u)) for the exact flow with w constant over the period "
            "[elementary, new]; the harness samples these entries with the exact solution "
            "(vehicle_maze.flow)",
        ),
        origin="flow bounds of the sampled vehicle (see flow.origin); Jacobian bounds of the "
        "sampled map x+ = xi(x, u, 0) in z = (x, u) and the disturbance effect "
        "xi(x, u, w) - xi(x, u, 0) in [w_lo, w_hi], derived from the vector field (see "
        "vehicle_jacobian_bounds) [elementary, new; independent review in "
        "reviews/2026-12-07-maze-jacobian]",
    )


def vehicle_jacobian_bounds(tau, u1_max, u2_max, w_bar):
    """Bounds on the partial derivatives of the sampled bicycle map and on its disturbance
    effect (derived, new, elementary).

    The map is xi(x, u, w), the state at time ``tau`` of dx/dt = f(x, u) + w
    ([reissig2017feedback], Sec. IX-A) with u and w constant, for |u_1| <= ``u1_max``,
    |u_2| <= ``u2_max`` < pi/2 and |w_i| <= ``w_bar[i]``. With
    alpha = arctan(tan(u_2)/2), s = u_1 / cos(alpha), omega = u_1 tan(u_2) and
    theta(t) = alpha + x_3 + omega t, the solution is x_3(t) = x_3 + omega t and
    x_1(t) = x_1 + int_0^t s cos(theta), x_2(t) = x_2 + int_0^t s sin(theta). With
    c = u1_max sqrt(1 + tan(u2_max)^2 / 4) >= |s| (1/cos(alpha) = sqrt(1 + tan(u_2)^2/4)):

    - d x_i(tau) / d x_3 = -+ int s sin/cos(theta): |.| <= tau c (i = 1, 2); x_3 moves
      one for one; x_1(tau) does not depend on x_2 nor x_2(tau) on x_1.
    - d/du_1: |ds/du_1| = 1/cos(alpha) <= b11 = sqrt(1 + tan(u2_max)^2/4) and
      |d omega/du_1| = |tan u_2| <= b31 = tan(u2_max), so rows 1, 2 are bounded by
      tau b11 + c b31 tau^2/2 and row 3 by tau b31.
    - d/du_2: d(s cos theta)/du_2 at t = 0 is s' cos - s alpha' sin, whose modulus is at
      most sqrt(s'^2 + (s alpha')^2) = |u_1| sec(u_2)^2 / 2 <= b12 = u1_max sec(u2_max)^2/2;
      the term t d omega/du_2 = t u_1 sec(u_2)^2 <= t b32, b32 = u1_max sec(u2_max)^2,
      adds c b32 t; integrated: rows 1, 2 <= tau b12 + c b32 tau^2/2, row 3 <= tau b32.
    - disturbance: xi(x, u, w) - xi(x, u, 0) has |.|_i <= tau w_bar_i + c w_bar_3 tau^2/2
      (i = 1, 2; |cos a - cos b| <= |a - b|) and |.|_3 <= tau w_bar_3.

    Returns ``(J_lo, J_hi, d_bar)``: (3, 5) bounds in z = (x, u) (symmetric, the identity
    added in x) and the (3,) bound of the disturbance effect.
    """
    tau, u1, u2 = float(tau), float(u1_max), float(u2_max)
    w_bar = np.asarray(w_bar, float)
    if not 0 <= u2 < np.pi / 2:
        raise ValueError("u2_max must lie in [0, pi/2)")
    b11 = np.sqrt(1 + np.tan(u2) ** 2 / 4)
    c = u1 * b11
    b31 = np.tan(u2)
    sec2 = 1 / np.cos(u2) ** 2
    b12, b32 = u1 * sec2 / 2, u1 * sec2
    row12 = [0.0, 0.0, tau * c, tau * b11 + c * b31 * tau**2 / 2, tau * b12 + c * b32 * tau**2 / 2]
    J = np.array([row12, row12, [0.0, 0.0, 0.0, tau * b31, tau * b32]])
    eye = np.hstack([np.eye(3), np.zeros((3, 2))])
    d12 = tau * w_bar[:2] + c * w_bar[2] * tau**2 / 2
    d_bar = np.array([d12[0], d12[1], tau * w_bar[2]])
    return eye - J, eye + J, d_bar


def _linear(b):
    """Exact knowledge of a discrete-time ``LinearSystem`` x+ = A x + B u + E w + c."""
    from ..core import Box

    s = b.system
    J = np.hstack([np.asarray(s.A, float), np.asarray(s.B, float)])
    W = b.noise.process
    if s.n_w == 0:
        w_lo = w_hi = np.zeros(s.n_x)
    elif not isinstance(W, Box):
        # a disturbance without a box support (e.g. Gaussian noise): no worst-case
        # knowledge, rather than assuming no disturbance
        return Knowledge(origin="linear entry whose disturbance has no box support")
    else:
        E = np.asarray(s.E, float)
        lo, hi = np.asarray(W.lo, float), np.asarray(W.hi, float)
        w_lo = np.maximum(E, 0) @ lo + np.minimum(E, 0) @ hi
        w_hi = np.maximum(E, 0) @ hi + np.minimum(E, 0) @ lo
    return Knowledge(
        signs=np.sign(J).astype(int),
        J_lo=J,
        J_hi=J,
        w_lo=w_lo,
        w_hi=w_hi,
        origin="derived from the linear system of the entry: the Jacobian is (A, B) "
        "exactly; the disturbance in state units is the box hull of E W (interval "
        "arithmetic, exact for each coordinate)",
        offset=np.asarray(s.c, float) if np.any(np.asarray(s.c, float) != 0) else None,
    )


def _thermal_two_zone(b):
    """The exact knowledge of the linear entry (:func:`_linear`) plus an order for which it
    is monotone. The entry is monotone for no orthant ([makdesi_hierarchical], Sec. II,
    says so: A_12 < 0), but it is monotone for the cone generated by (0, 1) and (-1, -0.3)
    on the states, {x : x_2 - 0.3 x_1 >= 0, -x_1 >= 0}, with u_1 read decreasing and u_2
    increasing. Derived here, not in the source: A and B, read in these orders, map each
    cone into the state cone (``ddma.core.maps_cone``, R-0051 Lemma 2, new, reviewed; for
    a linear map the test is exact: in the frame xi = M x the matrices M A M^-1 =
    [[0.675, 0.0025], [0.25, 0.775]] and M B diag(-1, 1) = [[0.045, 0.1], [0.15, 0]] are
    entrywise non-negative). The second generator lies just past the dominant eigenvector
    (1, 0.276) of A, so the cone is not on the edge of the test."""
    from ..core.geometry.cones import OrderCone

    base = _linear(b)
    return replace(
        base,
        state_order=OrderCone.from_generators(np.array([[0.0, -1.0], [1.0, -0.3]])),
        input_order=OrderCone.orthant([-1.0, 1.0]),
        origin=base.origin + "; order cone: derived (see ddma.catalogue._knowledge."
        "_thermal_two_zone), checked by maps_cone (R-0051 Lemma 2)",
    )


def _network(b):
    """The exact knowledge of a linear entry (:func:`_linear`, when sampled) plus its
    declared network structure (``setup["network"]``)."""
    from ..core import LinearSystem, is_discrete_time

    base = (
        _linear(b)
        if isinstance(b.system, LinearSystem) and is_discrete_time(b.system)
        else Knowledge()
    )
    return replace(
        base,
        network=b.setup["network"],
        origin=(base.origin + "; " if base.origin else "")
        + "network structure: setup of the entry (the source's decomposition into subsystems)",
    )


def _dcdc_boost(b):
    """Switched boost converter: affine modes, so the sampled step map of each mode is
    x+ = Phi_p x + c_p. The state Jacobian is Phi_1 or Phi_2 (box hull of the two); the
    input is the mode, and F(x, 2) - F(x, 1) = (Phi_2 - Phi_1) x + c_2 - c_1, whose box hull
    over X bounds the change between the two allowed modes. NOTE: this input column is a
    secant per unit of u for the finite input set {1, 2} (the modes are exactly 1 apart),
    not a derivative: the vector field is defined only at u = 1, 2, so methods must use the
    modes as point inputs."""
    if getattr(b.system.time, "period", None) is None or "sampled" not in b.tags:
        return Knowledge(origin="continuous-time entry: knowledge is for its sampled model")
    s = b
    sysm = s.system
    pts = np.sort(np.asarray(s.sets["U"].points, float), axis=0)
    if not np.array_equal(pts, [[1.0], [2.0]]):
        return Knowledge(origin="dcdc_boost with other modes than {1, 2}: no knowledge")
    X = s.sets["X"]
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    c, w = (lo + hi) / 2, (hi - lo) / 2
    n = len(c)
    base = np.vstack([c, c + np.diag(w)])
    mats, offs = [], []
    for u in (1.0, 2.0):
        Y = np.asarray(sysm.step(base, np.full((n + 1, 1), u), np.zeros((n + 1, 0))), float)
        Phi = ((Y[1:] - Y[0]) / w[:, None]).T
        mats.append(Phi)
        offs.append(Y[0] - Phi @ c)
    D, dc = mats[1] - mats[0], offs[1] - offs[0]
    sec_lo = np.maximum(D, 0) @ lo + np.minimum(D, 0) @ hi + dc
    sec_hi = np.maximum(D, 0) @ hi + np.minimum(D, 0) @ lo + dc
    J_lo = np.hstack([np.minimum(*mats), sec_lo[:, None]])
    J_hi = np.hstack([np.maximum(*mats), sec_hi[:, None]])
    # widen each end outward by 1e-9 of its own size against rounding in the finite
    # differences (exact for affine maps in exact arithmetic); an end that is exactly 0 is a
    # structural zero (identical evaluations) and stays 0, which keeps sign patterns
    J_lo, J_hi = J_lo - 1e-9 * np.abs(J_lo), J_hi + 1e-9 * np.abs(J_hi)
    from ..benchmarks.dcdc_boost import A1, A2
    from ..core.system.exponential import matrix_exponential
    from ..methods.symbolic import LipschitzGrowthBound

    tau = float(sysm.time.period)
    # the growth bound is for the source's modes: only when the run samples them
    same = all(
        np.allclose(Phi, matrix_exponential(A * tau), rtol=1e-6, atol=1e-9)
        for Phi, A in zip(mats, (A1, A2))
    )

    def lipschitz(u):
        # Thm. VIII.5: L_ii >= D_i f_i, L_ij >= |D_j f_i|; exact for the affine mode A_p
        L = np.array(A1 if float(u[0]) == 1.0 else A2, float)
        off = ~np.eye(n, dtype=bool)
        L[off] = np.abs(L[off])
        return L

    growth_bound = (
        None
        if not same
        else LipschitzGrowthBound(
            lipschitz,
            tau,
            np.zeros(n),
            origin="derived: Reissig et al. 2017, Thm. VIII.5 with L(u) = A_p, off-diagonal "
            "entries in absolute value (as the boost example of hsu2018lazy's tool MASCOT); no "
            "disturbance",
        )
    )
    return Knowledge(
        J_lo=J_lo,
        J_hi=J_hi,
        w_lo=np.zeros(n),
        w_hi=np.zeros(n),
        growth_bound=growth_bound,
        origin="derived (not printed in girard2010approximately): the sampled step map of "
        "each affine mode read from n + 1 evaluations (exact for an affine map up to "
        "rounding, widened by 1e-9 relative); state Jacobian = box hull of the two mode "
        "matrices; input column = box "
        "hull over X of F(x, 2) - F(x, 1) (secant between the two modes); no disturbance; "
        "growth bound of the vector field (Reissig et al. 2017, Thm. VIII.5)",
    )


def _dc_motor_pola(b):
    """DC motor of Pola and Tabuada 2009 (Sec. 6): the exact knowledge of the sampled linear
    system (as every discrete-time linear entry) plus a growth bound of the continuous-time
    vector field for the sampling period (Reissig et al. 2017, Thm. VIII.5: L = A with its
    off-diagonal entries in absolute value, exact for a linear field; the load torque enters
    as E v, so w_bar = |E| v_bar in state units) [elementary]."""
    from ..benchmarks import dc_motor
    from ..core import LinearSystem, is_discrete_time
    from ..core.system.exponential import matrix_exponential
    from ..methods.symbolic import LipschitzGrowthBound

    if not (isinstance(b.system, LinearSystem) and is_discrete_time(b.system)):
        return Knowledge(origin="continuous-time entry: knowledge is for its sampled model")
    base = _linear(b)
    tau = float(b.system.time.period)
    sup = getattr(b.system.disturbance, "support", None)
    same_w = (
        sup is not None
        and np.allclose(sup.lo, dc_motor.W.lo)
        and np.allclose(sup.hi, dc_motor.W.hi)
    )
    if not (
        same_w
        and np.allclose(
            np.asarray(b.system.A, float), matrix_exponential(dc_motor.A * tau), atol=1e-12
        )
    ):
        return base  # a variant with other dynamics: no growth bound of the source's motor
    L = np.array(dc_motor.A, float)
    off = ~np.eye(len(L), dtype=bool)
    L[off] = np.abs(L[off])
    v_bar = np.maximum(np.abs(dc_motor.W.lo), np.abs(dc_motor.W.hi))
    growth_bound = LipschitzGrowthBound(
        L,
        tau,
        np.abs(dc_motor.E) @ v_bar,
        origin="derived: Reissig et al. 2017, Thm. VIII.5 with L = A (|off-diagonal|) and "
        "w_bar = |E| v_bar of the continuous-time motor",
    )
    return replace(
        base,
        growth_bound=growth_bound,
        origin=base.origin + "; growth bound of the continuous-time vector field (Thm. VIII.5)",
    )


def _pendulum_janssens(b):
    """Pendulum of Janssens et al. 2025 (Sec. IV-A), sampled by the harness: the growth bound
    of [reissig2017feedback], Thm. VIII.5, with L = ((0, 1), (g/l, 0)) (``lipschitz_matrix``:
    |D_omega f_1| = 1, |D_theta f_2| <= g/l, zero diagonal; exact for the vector field), and
    flow bounds L_x = |e^{L tau}|_inf, L_w = 0 (no disturbance) [elementary]. The harness's
    sampled step is classical Runge-Kutta, whose error the growth bound does not cover, so the
    knowledge is marked uncertified (as the Reissig-Rungger pendulum reproduction)."""
    from ..benchmarks import pendulum_janssens as pj
    from ..core import is_discrete_time
    from ..core.system.exponential import matrix_exponential
    from ..core.system.statespace import rk4_step
    from ..methods.symbolic import LipschitzGrowthBound

    if not is_discrete_time(b.system) or getattr(b.system.time, "period", None) is None:
        return Knowledge(origin="continuous-time entry: knowledge is for its sampled model")
    tau = float(b.system.time.period)
    # a variant with other dynamics under the same id gets no knowledge of the source's field
    probe = np.array([[0.3, -1.0], [2.0, 4.0], [-2.5, 0.5]])
    u = np.array([[1.0], [-6.0], [3.0]])
    ref = rk4_step(lambda x, uu, w: pj.vector_field(x, uu), probe, u, None, tau, 200)
    got = b.system.step(probe, u, np.zeros((len(probe), b.system.n_w or 0)))
    if not np.allclose(got, ref, rtol=0, atol=1e-6):
        return Knowledge(origin="a variant of the pendulum: no knowledge of the source's field")
    L = pj.lipschitz_matrix()
    how = (
        "derived: Reissig et al. 2017, Thm. VIII.5 with L = ((0, 1), (g/l, 0)) of the "
        "pendulum's vector field; the sampled step is Runge-Kutta without an error bound"
    )
    growth_bound = LipschitzGrowthBound(L, tau, np.zeros(2), origin=how, certified=False)
    return Knowledge(
        growth_bound=growth_bound,
        flow=FlowBounds(
            L_x=float(np.abs(matrix_exponential(L * tau)).sum(axis=1).max()),
            L_w=0.0,
            w_bar=np.zeros(2),
            tau=tau,
            origin=how,
            certified=False,
        ),
        origin="growth bound and flow bounds of the pendulum's vector field (see flow.origin)",
    )


def _marine_vessel(b):
    """Marine vessel of Devonport et al. 2021 (Sec. IV), sampled exactly, no disturbance.

    With r(u) = sqrt(u1^2 + u2^2): |df1/dx3|, |df2/dx3| <= r(u), all other partial derivatives
    of f in x vanish, so L(u) of [reissig2017feedback], Thm. VIII.5, has only L13 = L23 = r(u).
    The exact solution is x1+ = x1 + int_0^tau (u1 cos a - u2 sin a) dt with a = x3 + u3 t (x2+
    alike), x3+ = x3 + tau u3. So, with rm the largest r(u) on U: d/dx3 is bounded by tau rm,
    d/du1 and d/du2 by tau, d/du3 (which moves the angle by t) by rm tau^2 / 2, in rows 1 and 2;
    the identity in x is exact [elementary]."""
    from ..benchmarks import marine_vessel as mv
    from ..core import is_discrete_time
    from ..methods.symbolic import LipschitzGrowthBound

    if not is_discrete_time(b.system) or getattr(b.system.time, "period", None) is None:
        return Knowledge(origin="continuous-time entry: knowledge is for its sampled model")
    tau = float(b.system.time.period)
    # a variant with other dynamics under the same id gets no knowledge of the source's field
    probe = np.array([[1.0, 2.0, 0.3], [4.0, 5.0, -2.0], [6.0, 1.0, 1.0]])
    u = np.array([[0.18, 0.05, 0.1], [0.1, -0.05, 0.0], [0.0, 0.02, -0.07]])
    got = b.system.step(probe, u, np.zeros((3, b.system.n_w or 0)))
    if not np.allclose(got, mv.flow(probe, u, tau), rtol=0, atol=1e-9):
        return Knowledge(origin="a variant of the vessel: no knowledge of the source's field")
    U = b.sets["U"]
    rm = float(np.hypot(*np.maximum(np.abs(U.lo), np.abs(U.hi))[:2]))
    how = (
        "derived from the vessel's vector field: |df1/dx3|, |df2/dx3| <= sqrt(u1^2 + u2^2), all "
        "other partial derivatives in x vanish [elementary]"
    )

    def lipschitz(u):
        r = float(np.hypot(u[0], u[1]))
        return np.array([[0.0, 0.0, r], [0.0, 0.0, r], [0.0, 0.0, 0.0]])

    row = [0.0, 0.0, tau * rm, tau, tau, rm * tau**2 / 2]
    J = np.array([row, row, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    fixed = np.zeros((3, 6))
    fixed[:, :3] = np.eye(3)
    fixed[2, 5] = tau
    return Knowledge(
        J_lo=fixed - J,
        J_hi=fixed + J,
        w_lo=np.zeros(3),
        w_hi=np.zeros(3),
        features=((0, 2, 3, 4, 5), (1, 2, 3, 4, 5), (2, 5)),
        growth_bound=LipschitzGrowthBound(lipschitz, tau, np.zeros(3), origin=how),
        flow=FlowBounds(L_x=1.0 + tau * rm, L_w=0.0, w_bar=np.zeros(3), tau=tau, origin=how),
        origin="flow bounds of the sampled vessel (see flow.origin); Jacobian bounds of the "
        "exact sampled map in z = (x, u); no disturbance",
    )


def _jet_engine_lavaei(b):
    # x1+ = x1 + tau (-x2 - 1.5 x1^2 - 0.5 x1^3), x2+ = x2 + tau (x1 - u) on |x1| <= 0.5:
    # d x1+/d x1 = 1 - tau (3 x1 + 1.5 x1^2), and 3 x1 + 1.5 x1^2 is increasing for x1 > -1
    from ..benchmarks.lavaei_frazzoli import TAU

    lo, hi = float(b.sets["X"].lo[0]), float(b.sets["X"].hi[0])
    J_lo = np.array([[1 - TAU * (3 * hi + 1.5 * hi**2), -TAU, 0.0], [TAU, 1.0, -TAU]])
    J_hi = np.array([[1 - TAU * (3 * lo + 1.5 * lo**2), -TAU, 0.0], [TAU, 1.0, -TAU]])
    return Knowledge(
        signs=np.array([[1, -1, 0], [1, 1, -1]]),
        J_lo=J_lo,
        J_hi=J_hi,
        w_lo=np.zeros(2),
        w_hi=np.zeros(2),
        partly_known=PartlyKnown(  # the terms in x1^2 and x1^3 are unknown
            np.array([[1.0, -TAU], [TAU, 1.0]]),
            np.array([[0.0], [-TAU]]),
            np.zeros(2),
            (_polynomial_residual(0, 0, [0, 0, -1.5 * TAU, -0.5 * TAU], b.sets["X"]),),
        ),
        whole_map=WholeMap(  # rkhs_approximation, norms times 1.5 (tests/test_gp_verification.py)
            (2.5, 2.5, 2.5), (0.0, 0.0), (7.5, 7.7), (7e-5, 7e-5)
        ),
        origin="derived from eq. (6.1) of Lavaei and Frazzoli 2023 on X (no disturbance)",
    )


def _unicycle_mpc_online(b):
    """The Euler step of ADHS 2024 eq. (17) (``makdesi2024online``, Sec. 5): x+ = x + dT f(x, u)
    + dT d. The source prints no derivative bounds; these are the true global ones of (17)
    on the stated ranges (as in ``reproductions/adhs2024_online_mpc.py``):
    |d(v cos theta)/d theta|, |d(v sin theta)/d theta| <= v_max = 2, |d/dv| <= 1;
    d(v tan(delta) / L)/dv in [-tan(pi/4) / L, tan(pi/4) / L] = [-10, 10] and
    d/d delta = v / (L cos^2 delta) in [0, 2 * 2 / 0.1] = [0, 40] [elementary]. The identity
    in x is exact (the known part of the step), the heading is periodic."""
    from ..benchmarks.unicycle_mpc import DT

    eye = np.hstack([np.eye(3), np.zeros((3, 2))])
    inc_lo = np.zeros((3, 5))
    inc_hi = np.zeros((3, 5))
    inc_lo[0, 2] = inc_lo[1, 2] = -2.0
    inc_hi[0, 2] = inc_hi[1, 2] = 2.0
    inc_lo[0, 3] = inc_lo[1, 3] = -1.0
    inc_hi[0, 3] = inc_hi[1, 3] = 1.0
    inc_lo[2, 3], inc_hi[2, 3] = -10.0, 10.0
    inc_lo[2, 4], inc_hi[2, 4] = 0.0, 40.0
    w = 0.05 * DT * np.ones(3)
    return Knowledge(
        J_lo=eye + DT * inc_lo,
        J_hi=eye + DT * inc_hi,
        w_lo=-w,
        w_hi=w,
        features=((0, 2, 3), (1, 2, 3), (2, 3, 4)),
        periodic={2: 2 * np.pi},
        origin="derived (not printed in makdesi2024online): the true global derivative "
        "bounds of eq. (17) on theta in [-pi, pi], v in [0, 2], delta in [-pi/4, pi/4], "
        "times dT = 0.2 s, plus the exact identity in x; W = dT [-0.05, 0.05]^3; heading "
        "periodic (period 2 pi)",
    )


def _mountain_car(b):
    """Held mountain car of Coppola et al. 2026: no disturbance; no derivative bounds are
    declared (they grow over the 50 held steps, and the clipping has kinks)."""
    return Knowledge(
        w_lo=np.zeros(2),
        w_hi=np.zeros(2),
        origin="the entry has no disturbance; nothing else is declared",
    )


def _ring_samari(b):
    # x_i+ = 0.6 tanh(x_i) + 0.06 sin(x_i + u_i) + 0.03 u_i^3 + g(x_{i-1}, x_{i+1}) with |x| <= b,
    # |u| <= 2. d/dx_i = 0.6 (1 - tanh^2) + 0.06 cos in [0.6 (1 - tanh(b)^2) - 0.06, 0.66];
    # d/du_i = 0.06 cos(x_i + u_i) + 0.09 u_i^2: for |x_i + u_i| <= pi/2 it is >= 0, otherwise
    # |u_i| >= pi/2 - b and 0.09 u_i^2 > 0.06, so it lies in [0, 0.42];
    # dg/dl = 0.48 l^2 + 2 l r^2 / (1 + l^2 r^2) with |2 l r^2| <= 2 b^3
    from ..benchmarks.ring_samari import N_RING, U_AGENT, X_AGENT

    b_, n = X_AGENT, N_RING
    lo, hi = np.zeros((n, 2 * n)), np.zeros((n, 2 * n))
    for i in range(n):
        lo[i, i], hi[i, i] = 0.6 * (1 - np.tanh(b_) ** 2) - 0.06, 0.66
        lo[i, n + i], hi[i, n + i] = 0.0, 0.06 + 0.09 * U_AGENT**2
        for j in ((i - 1) % n, (i + 1) % n):
            lo[i, j], hi[i, j] = -2 * b_**3, 0.48 * b_**2 + 2 * b_**3
    return Knowledge(
        J_lo=lo,
        J_hi=hi,
        w_lo=np.zeros(n),
        w_hi=np.zeros(n),
        origin="derived from the equations of [samari2026smallgain], Sec. VII-C, on X x U",
    )


def _polynomial_samari(b):
    # x1+ = x1 + tau x2, x2+ = x2 + tau (x1^2 + u): the only varying derivative is 2 tau x1
    from ..benchmarks.polynomial_samari import TAU

    lo, hi = b.sets["X"].lo[0], b.sets["X"].hi[0]
    return Knowledge(
        J_lo=np.array([[1.0, TAU, 0.0], [2 * TAU * lo, 1.0, TAU]]),
        J_hi=np.array([[1.0, TAU, 0.0], [2 * TAU * hi, 1.0, TAU]]),
        w_lo=np.zeros(2),
        w_hi=np.zeros(2),
        polynomial_degree=2,
        origin="derived from eq. (4.1) of arXiv:2412.03892v1 on X (no disturbance)",
    )


def _circular_rooms(b):
    """The ring of heated rooms (:mod:`ddma.benchmarks.circular_rooms`) with its default
    parameters: exact derivative bounds on X x U. Every own coefficient is at least
    1 - 2 a - b - m u_max = 0.001 and T_h exceeds every temperature in X, so the map is
    increasing in every state and input it depends on."""
    from ..benchmarks.circular_rooms import jacobian_bounds

    lo, hi = jacobian_bounds(b.sets["X"])
    if np.any(lo < 0):
        raise ValueError("the ring of rooms is monotone only below T_h with 2 a + b + m u_max < 1")
    return Knowledge(
        signs=np.sign(hi).astype(int),
        J_lo=lo,
        J_hi=hi,
        w_lo=np.zeros(len(lo)),
        w_hi=np.zeros(len(lo)),
        origin="derived from Sec. 4.1 of arXiv:1805.06271v2 on X x U (no disturbance)",
    )


def _sirs_epidemic(b):
    """Epidemic of Ding et al. 2023, sampled by the harness: the growth bound of
    [reissig2017feedback], Thm. VIII.5, with the matrix of ``lipschitz_matrix`` on the state
    set, and the flow bounds that follow from it [elementary]. The sampled step is classical
    Runge-Kutta, whose error the bound does not cover, and neither does it cover runs that leave
    the state set between two samples, so the knowledge is marked uncertified."""
    from ..benchmarks import sirs_epidemic as se
    from ..core import is_discrete_time
    from ..core.system.exponential import matrix_exponential
    from ..core.system.statespace import rk4_step
    from ..methods.symbolic import LipschitzGrowthBound

    if not is_discrete_time(b.system) or getattr(b.system.time, "period", None) is None:
        return Knowledge(origin="continuous-time entry: knowledge is for its sampled model")
    tau = float(b.system.time.period)
    probe = np.array([[0.5, 0.07], [0.8, 0.09], [0.95, 0.02]])
    u = np.array([[0.26], [0.17], [0.22]])
    ref = rk4_step(lambda x, uu, w: se.vector_field(x, uu), probe, u, None, tau, 200)
    got = b.system.step(probe, u, np.zeros((len(probe), b.system.n_w or 0)))
    if not np.allclose(got, ref, rtol=0, atol=1e-7):
        return Knowledge(origin="a variant of the epidemic: no knowledge of the source's field")
    L = se.lipschitz_matrix()
    how = (
        "derived: Reissig et al. 2017, Thm. VIII.5 with bounds of the Jacobian on X; the sampled "
        "step is Runge-Kutta without an error bound"
    )
    return Knowledge(
        growth_bound=LipschitzGrowthBound(L, tau, np.zeros(2), origin=how, certified=False),
        flow=FlowBounds(
            L_x=float(np.abs(matrix_exponential(L * tau)).sum(axis=1).max()),
            L_w=0.0,
            w_bar=np.zeros(2),
            tau=tau,
            origin=how,
            certified=False,
        ),
        origin="growth bound and flow bounds of the epidemic's vector field (see flow.origin)",
    )


_KNOWN = {
    "scalar_map_tac": _scalar_map_tac,
    "scalar_map_thesis": _scalar_map_thesis,
    "acc2d_l4dc": _acc2d_l4dc,
    "lorenz_tac": _lorenz_tac,
    "lotka_volterra_2d": _lotka_volterra_2d,
    "lotka_volterra_2d_euler": _lotka_volterra_2d,
    "nonlinear_chain_10d": _chain,
    "nonlinear_chain_10d_open": _chain,
    "acc_force_ifac": _acc_force_ifac,
    "vehicle_ct_saoud": _vehicle_ct_saoud,
    "vehicle_reach_ajeleye": _vehicle_maze,
    "vehicle_reach_kazemi": _vehicle_maze,
    "vehicle_reach_course": _vehicle_maze,
    "dcdc_boost": _dcdc_boost,
    "dc_motor_pola": _dc_motor_pola,
    "pendulum_janssens": _pendulum_janssens,
    "marine_vessel": _marine_vessel,
    "sirs_epidemic": _sirs_epidemic,
    "mountain_car": _mountain_car,
    "jet_engine_lavaei": _jet_engine_lavaei,
    "nonlinear_ring_samari": _ring_samari,
    "polynomial_samari": _polynomial_samari,
    "polynomial_samari_reach": _polynomial_samari,
    "consensus_network_zamani": _network,
    "rooms3_swikir": _circular_rooms,
    "rooms4_meyer": _circular_rooms,
    "double_integrators_ghasemi": _network,
    "thermal_two_zone": _thermal_two_zone,
    "unicycle_mpc_online": _unicycle_mpc_online,
}


def knowledge(benchmark) -> Knowledge:
    """The prior knowledge of an entry (an empty record for entries without any).

    A discrete-time :class:`ddma.core.LinearSystem` without a registered record gets its
    exact knowledge (Jacobian (A, B), disturbance hull of E W, signs of (A, B)).
    """
    own = getattr(benchmark, "knowledge", None)
    if isinstance(own, Knowledge):  # a MethodView carries the knowledge declared for it
        return own
    make = _KNOWN.get(benchmark.id)
    if make is not None:
        return make(benchmark)
    from ..core import LinearSystem, is_discrete_time

    if isinstance(benchmark.system, LinearSystem) and is_discrete_time(benchmark.system):
        return _linear(benchmark)
    return Knowledge()


def register_knowledge(benchmark_id: str, make) -> None:
    """Add (or replace) the knowledge of an entry: ``make(benchmark) -> Knowledge``.

    For entries defined outside ``ddma.benchmarks`` (and for tests), until the core records
    of roadmap M1 carry assumptions.
    """
    _KNOWN[benchmark_id] = make


def unregister_knowledge(benchmark_id: str) -> None:
    """Remove the knowledge registered for an entry."""
    _KNOWN.pop(benchmark_id, None)


def flips(signs, n_x: int):
    """Coordinate flips that make a system monotone increasing, from its sign matrix.

    ``signs`` is ``(n_x, n_x + n_u)`` for the successor of ``(x, u)``. The system is monotone
    in the usual sense after the change of coordinates ``x_i -> s_i x_i``, ``u_j -> s_j u_j``
    exactly when ``signs[i, j] = s_i s_j`` wherever ``signs[i, j] != 0``. Returns the vector
    ``s`` (state part, then input part), or ``None`` if no such flips exist.
    """
    S = np.asarray(signs)
    n_in = S.shape[1]
    s = np.zeros(n_in, int)
    s[0] = 1
    changed = True
    while changed:  # propagate s_j = signs[i, j] s_i along nonzero entries (both ways)
        changed = False
        for i in range(n_x):
            for j in range(n_in):
                if S[i, j] == 0:
                    continue
                if s[i] and not s[j]:
                    s[j] = S[i, j] * s[i]
                    changed = True
                elif s[j] and not s[i] and j < n_x:
                    s[i] = S[i, j] * s[j]
                    changed = True
                elif s[i] and s[j] and S[i, j] != s[i] * s[j]:
                    return None
        if not changed and np.any(s == 0):  # a coordinate not linked yet: start it at +1
            s[np.flatnonzero(s == 0)[0]] = 1
            changed = True
    return s
