"""Girard, Pola and Tabuada, "Approximately bisimilar symbolic models for incrementally stable
switched systems", IEEE TAC 55(1), 116-126, 2010 (read as arXiv:0807.5022), Sec. 5,
recomputed with ``ddma.switched_symbolic``.

1. Sec. 5.1, boost DC-DC converter (state (i_l, 5 v_c), tau = 0.5): the printed common
   metric M, its rates kappa_p and constants, and the rule "eta <= eps / 145" of (4.1);
   ddma's own common metric by SDP.
2. The symbolic models for eta = 1/(40 sqrt 2), eps = 2.6 (Fig. 3) and eta = 1/(4000 sqrt 2),
   eps = 0.026 (642001 states, Fig. 4) on I' = [1.3, 1.7] x [5.7, 5.8], the maximal
   controller keeping the symbolic state in I' (the concrete state then stays in
   I = I' enlarged by eps), and a lazy closed-loop trajectory of the exact flow (Fig. 4
   right).
3. Sec. 5.2, two modes with dwell time (tau = 0.5, tau_d = 2): the printed constants
   (kappa = 0.25, mu = 2, gamma(s) = 2 s), the dwell condition tau_d > log(mu) / kappa,
   the rule "eta <= eps / 48" of (4.3), the model for eta = 1/(100 sqrt 2), eps = 0.34
   (7696008 states), the maximal controller for I' = [-6, 6] x [-4, 4] avoiding
   U' = [-1.5, 1.5] x [-1, 1], and a lazy closed-loop trajectory with dwell time.

Run: ``python reproductions/tac2010_girard.py``.
"""

from __future__ import annotations

import numpy as np

from ddma.benchmarks.dcdc_boost import A1, A2, B
from ddma.core import Box
from ddma.switched_symbolic import (
    affine_flow,
    build_switched_model,
    switched_certificate,
    switched_safety_controller,
)

TAU = 0.5
M_PRINTED = np.array([[1.0224, 0.0084], [0.0084, 1.0031]])
I_BOOST = Box([1.3, 5.7], [1.7, 5.8])
FLOWS_BOOST = [affine_flow(A, B, TAU) for A in (A1, A2)]

E_A1 = np.array([[-0.25, 1.0], [-2.0, -0.25]])
E_A2 = np.array([[-0.25, 2.0], [-1.0, -0.25]])
E_B1, E_B2 = np.array([-0.25, -2.0]), np.array([0.25, 1.0])
E_M = [np.diag([2.0, 1.0]), np.diag([1.0, 2.0])]
I_EX2, U_EX2 = Box([-6.0, -4.0], [6.0, 4.0]), Box([-1.5, -1.0], [1.5, 1.0])
FLOWS_EX2 = [affine_flow(E_A1, E_B1, TAU), affine_flow(E_A2, E_B2, TAU)]


def enlarge(S: Box, r: float) -> Box:
    """The box ``S`` enlarged by ``r`` on every side."""
    return Box(np.asarray(S.lo) - r, np.asarray(S.hi) + r)


def item_1():
    c = switched_certificate([A1, A2], P=M_PRINTED)
    r = 1 / c.max_eta(1.0, TAU)
    print(
        f"5.1 printed M: kappa_p = {c.rates[0]:.6f}, {c.rates[1]:.6f} (printed 0.014); "
        f"alpha_lo = {c.alpha_lo:.5f} (printed 1), alpha_hi = gamma = {c.alpha_hi:.4f} "
        f"(printed 1.0127); (4.1): eta <= eps / {r:.2f} (printed eps / 145)"
    )
    for eta, eps in ((1 / (40 * np.sqrt(2)), 2.6), (1 / (4000 * np.sqrt(2)), 0.026)):
        print(f"  eta = {eta:.6g}, eps = {eps}: max_eta(eps) = {c.max_eta(eps, TAU):.6g}")
    try:
        s = switched_certificate([A1, A2], tau=TAU)
        print(
            f"  ddma SDP common metric: kappa = {s.rate:.5f}, eta <= eps / "
            f"{1 / s.max_eta(1.0, TAU):.2f}"
        )
    except ImportError:  # pragma: no cover - depends on the extra
        print("  ddma SDP common metric: CVXPY not installed")
    return c


def classes(ctrl):
    """Winning points by allowed modes: mode 1 only, mode 2 only, both."""
    a = ctrl.allowed[ctrl.winning]
    return int(np.sum(a[:, 0] & ~a[:, 1])), int(np.sum(~a[:, 0] & a[:, 1])), int(np.sum(a.all(1)))


def lazy_run_common(ctrl, x, mode, steps):
    """Exact closed loop with the lazy strategy (keep the mode when allowed)."""
    xs, ms = [x], [mode]
    for _ in range(steps):
        mode = ctrl.lazy_mode(x, mode)
        if mode == 0:
            return np.array(xs), ms, False
        x = FLOWS_BOOST[mode - 1](x[None])[0]
        xs.append(x)
        ms.append(mode)
    return np.array(xs), ms, True


def item_2(c):
    for eta, eps in ((1 / (40 * np.sqrt(2)), 2.6), (1 / (4000 * np.sqrt(2)), 0.026)):
        m = build_switched_model(
            FLOWS_BOOST, c, I_BOOST, eps=eps, eta=eta, tau=TAU, flow_error_certified=True
        )
        inside = int(np.sum(m.successor >= 0))
        msg = (
            f"5.1 eta = 1/({eta**-1 / np.sqrt(2):.0f} sqrt 2), eps = {eps}: {m.n_states} "
            f"states, {inside} of {m.n_states * 2} transitions stay in I'; relation "
            f"{m.guarantee.status}"
        )
        ctrl = switched_safety_controller(m, enlarge(I_BOOST, eps))
        k1, k2, kb = classes(ctrl)
        msg += (
            f"; controller keeping q in I': {ctrl.n_winning} winning (mode 1 only {k1}, mode 2 "
            f"only {k2}, both {kb})"
        )
        sound = switched_safety_controller(m, I_BOOST)
        msg += f"; with the eps-ball inside I': {sound.n_winning}"
        print(msg)
        if eps < 1:
            q = int(np.flatnonzero(ctrl.winning)[len(np.flatnonzero(ctrl.winning)) // 2])
            xs, ms, ok = lazy_run_common(
                ctrl, m.points[q] + 0.3 * eps * np.array([1, -1]) / 2, 1, 400
            )
            Ibig = enlarge(I_BOOST, eps)
            safe = bool(np.all((xs >= Ibig.lo) & (xs <= Ibig.hi)))
            sw = int(np.sum(np.diff(ms) != 0))
            print(
                f"  lazy closed loop, 400 periods of the exact flow: related throughout {ok}, "
                f"inside I = I' + eps {safe}, {sw} switches, i_l in "
                f"[{xs[:, 0].min():.4f}, {xs[:, 0].max():.4f}]"
            )


def lazy_run_dwell(ctrl, x, mode, steps):
    """Exact closed loop of the dwell model with the lazy strategy."""
    N = ctrl.model.dwell
    i, xs, ms = 0, [x], [mode]
    for _ in range(steps):
        nxt = ctrl.next_mode(x, mode, i)
        if nxt == 0:
            return np.array(xs), ms, False
        x = FLOWS_EX2[mode - 1](x[None])[0]  # the current mode acts over the period
        i = 0 if nxt != mode else min(i + 1, N - 1)
        mode = nxt
        xs.append(x)
        ms.append(mode)
    return np.array(xs), ms, True


def item_3():
    c = switched_certificate([E_A1, E_A2], P=E_M)
    print(
        f"5.2 printed M_1, M_2 with V_p = ||x - y||_(M_p): kappa_p = {c.rates[0]:.4f}, "
        f"{c.rates[1]:.4f} (printed 0.25); alpha_hi = gamma = {c.alpha_hi:.4f}, mu = "
        f"{c.mu:.4f} (printed 2 s, 2 s, mu = 2)"
    )
    k = c.rate
    print(
        f"  dwell condition: log(mu)/kappa = {np.log(c.mu) / k:.4f} < tau_d = 2 holds; with "
        f"the printed mu = 2: log(2)/kappa = {np.log(2) / k:.4f} > 2 fails (and (4.3) is "
        f"negative: 1/mu - e^(-kappa tau_d) = {0.5 - np.exp(-k * 2):.4f})"
    )
    print(f"  (4.3) with N = 4: eta <= eps / {1 / c.max_eta(1.0, TAU, 4):.2f} (printed eps / 48)")
    eta, eps = 1 / (100 * np.sqrt(2)), 0.34
    m = build_switched_model(
        FLOWS_EX2, c, I_EX2, eps=eps, eta=eta, tau=TAU, dwell=4, flow_error_certified=True
    )
    print(
        f"  eta = 1/(100 sqrt 2), eps = 0.34, N = 4: {m.n_points} lattice points, "
        f"{m.n_states} symbolic states (printed 7696008); delta_i = "
        f"{np.round(m.levels(), 4).tolist()}; relation {m.guarantee.status}"
    )
    shrunk = Box(np.asarray(U_EX2.lo) + eps, np.asarray(U_EX2.hi) - eps)
    ctrl = switched_safety_controller(m, enlarge(I_EX2, eps), [shrunk])
    W = ctrl.winning[:, :, m.dwell - 1]
    print(
        f"  controller (I' and U' on the lattice points; concrete: I' + eps, U' - eps): "
        f"{ctrl.n_winning} winning states; switching enabled (i = 3): mode 1 {int(W[:, 0].sum())}, "
        f"mode 2 {int(W[:, 1].sum())} points"
    )
    p = 1
    cand = np.flatnonzero(ctrl.winning[:, 0, 0])
    q = int(cand[np.argmin(np.linalg.norm(m.points[cand] - np.array([4.0, 2.0]), axis=1))])
    xs, ms, ok = lazy_run_dwell(ctrl, m.points[q] + np.array([0.05, -0.05]), p, 200)
    Ibig = enlarge(I_EX2, eps)
    in_i = bool(np.all((xs >= Ibig.lo) & (xs <= Ibig.hi)))
    in_u = bool(np.any(np.all((xs > shrunk.lo) & (xs < shrunk.hi), axis=1)))
    runs = np.diff(np.flatnonzero(np.diff(ms) != 0))
    print(
        f"  lazy closed loop from x0 = {np.round(xs[0], 3).tolist()}, 200 periods: related "
        f"throughout {ok}, inside I {in_i}, enters U {in_u}, {int(np.sum(np.diff(ms) != 0))} "
        f"switches, shortest run between switches {int(runs.min()) if len(runs) else 'n/a'} "
        f"periods (dwell N = 4)"
    )


if __name__ == "__main__":
    cert = item_1()
    item_2(cert)
    item_3()
