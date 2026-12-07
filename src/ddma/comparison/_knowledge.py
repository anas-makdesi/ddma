"""Prior knowledge that methods need and the benchmark records do not hold yet.

Monotonicity signs, Jacobian bounds and the disturbance in state units are assumptions of
the methods, not part of a system. Until the core records of roadmap M1 carry assumptions,
they are kept here, per entry, each with where it comes from. Values derived from the
equations of an entry (rather than printed in the source) say so.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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
    """

    signs: np.ndarray | None = None
    J_lo: np.ndarray | None = None
    J_hi: np.ndarray | None = None
    w_lo: np.ndarray | None = None
    w_hi: np.ndarray | None = None
    features: tuple[tuple[int, ...], ...] | None = None
    origin: str = ""
    excluded: str = ""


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
