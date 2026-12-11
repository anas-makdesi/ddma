"""Girard, "Controller synthesis for safety and reachability via approximate bisimulation",
Automatica 48(5), 947-953, 2012 (read as arXiv:1010.4672), Sec. 5, recomputed with
``ddma.methods.switched_symbolic``.

The boost DC-DC converter of Girard, Pola and Tabuada 2010 (``dcdc_boost``, state
(i_l, 5 v_c)), with the printed common metric M of that paper and the largest eta that (4.1)
allows for the precision. The source does not print eta or where its lattice sits; this
script uses ddma's lattice (spacing 2 eta / sqrt 2, through the origin).

1. Safety (Sec. 5, Fig. 1): tau = 1, eps = 0.05, O_s = [1.1, 1.6] x [5.4, 5.9]. The number
   of lattice points in C_eps(O_s) and E_eps(O_s) (Def. 3.4), the rounds of the maximal
   safety fixed point for each, and a lazy closed loop of the exact flow under the refined
   controller (Thm. 3.6).
2. Reachability (Sec. 5, Fig. 2-3): tau = 0.5, eps = 0.1, O_s = [0.65, 1.65] x [4.95, 5.95],
   O_t = [1.1, 1.6] x [5.4, 5.9]. The lattice points in C_eps(O_s) and E_eps(O_s), the rounds
   of the time-optimal (reach-avoid) fixed point for (C_eps(O_s), C_eps(O_t)) and for
   (E_eps(O_s), E_eps(O_t)), and closed loops of the exact flow under the controller (4.2):
   every run enters O_t within the bound (4.3) without leaving O_s (Thm. 4.4).

Run: ``python reproductions/automatica2012_girard.py``.
"""

from __future__ import annotations

import numpy as np

from ddma.benchmarks.dcdc_boost import A1, A2, B
from ddma.core import Box
from ddma.methods.switched_symbolic import (
    affine_flow,
    build_switched_model,
    switched_certificate,
    switched_reach_controller,
    switched_safety_controller,
)

M_PRINTED = np.array([[1.0224, 0.0084], [0.0084, 1.0031]])  # Girard-Pola-Tabuada 2010, 5.1
SAFE_1 = Box([1.1, 5.4], [1.6, 5.9])
SAFE_2, TARGET_2 = Box([0.65, 4.95], [1.65, 5.95]), Box([1.1, 5.4], [1.6, 5.9])
PRINTED = {
    "safety": {"C": 169744, "C_rounds": 2, "E": 383161, "E_rounds": 4},
    "reach": {"C": 674041, "C_rounds": 94, "E": 1520289, "E_rounds": 66},
}


def enlarge(S: Box, r: float) -> Box:
    """The box ``S`` enlarged by ``r`` on every side."""
    return Box(np.asarray(S.lo) - r, np.asarray(S.hi) + r)


def contracted(points, S: Box, eps: float) -> np.ndarray:
    """Lattice points in C_eps(S): the closed Euclidean eps-ball lies in the box ``S``."""
    return np.all((points - eps >= S.lo) & (points + eps <= S.hi), axis=1)


def expanded(points, S: Box, eps: float) -> np.ndarray:
    """Lattice points in E_eps(S): Euclidean distance at most eps from the box ``S``."""
    d = np.maximum(np.maximum(np.asarray(S.lo) - points, points - np.asarray(S.hi)), 0.0)
    return np.sqrt((d**2).sum(axis=1)) <= eps


def model(tau: float, eps: float, S: Box):
    """Certificate with the printed M and the lattice model of E_eps(S)'s bounding box."""
    c = switched_certificate([A1, A2], P=M_PRINTED)
    flows = [affine_flow(A, B, tau) for A in (A1, A2)]
    m = build_switched_model(flows, c, enlarge(S, eps), eps=eps, tau=tau, flow_error_certified=True)
    return m, flows


def safety_part(steps: int = 300) -> dict:
    """Item 1: counts, fixed-point rounds, and a lazy closed loop."""
    tau, eps = 1.0, 0.05
    m, flows = model(tau, eps, SAFE_1)
    T = m.finite_transitions()
    C, E = contracted(m.points, SAFE_1, eps), expanded(m.points, SAFE_1, eps)
    rC, rE = T.safety(C), T.safety(E)
    ctrl = switched_safety_controller(m, SAFE_1)
    assert np.array_equal(ctrl.winning, rC.winning)
    # lazy closed loop (keep the mode when allowed) from a related point near the centre
    q = np.flatnonzero(ctrl.winning)
    q = q[np.argmin(np.linalg.norm(m.points[q] - np.array([1.35, 5.65]), axis=1))]
    x, mode, inside, related, switches = m.points[q] + 0.01, 1, True, True, 0
    for _ in range(steps):
        new = ctrl.lazy_mode(x, mode)
        if new == 0:
            related = False
            break
        switches += new != mode
        mode = new
        x = flows[mode - 1](x[None])[0]
        inside &= bool(np.all((x >= SAFE_1.lo) & (x <= SAFE_1.hi)))
    out = {
        "eta": m.eta, "C": int(C.sum()), "C_rounds": rC.iterations,
        "C_winning": int(rC.winning.sum()),
        "E": int(E.sum()), "E_rounds": rE.iterations, "E_winning": int(rE.winning.sum()),
        "status": ctrl.guarantee.status, "loop_related": related, "loop_inside": inside,
        "loop_switches": int(switches),
    }  # fmt: skip
    return out


def reach_part(n_runs: int = 60, seed: int = 0) -> dict:
    """Item 2: counts, fixed-point rounds, and closed loops under the controller (4.2)."""
    tau, eps = 0.5, 0.1
    m, flows = model(tau, eps, SAFE_2)
    T = m.finite_transitions()
    Cs, Es = contracted(m.points, SAFE_2, eps), expanded(m.points, SAFE_2, eps)
    Ct, Et = Cs & contracted(m.points, TARGET_2, eps), Es & expanded(m.points, TARGET_2, eps)
    rC = T.reach_avoid(Ct, ~Cs, backend="numpy")
    rE = T.reach_avoid(Et, ~Es, backend="numpy")
    ctrl = switched_reach_controller(m, SAFE_2, TARGET_2)
    assert np.array_equal(ctrl.winning, rC.winning) and np.array_equal(ctrl.value, rC.value)
    rng = np.random.default_rng(seed)
    X = rng.uniform(SAFE_2.lo, SAFE_2.hi, (20 * n_runs, 2))
    bound = ctrl.entry_bound(X)
    keep = np.flatnonzero(np.isfinite(bound))[:n_runs]
    X, bound = X[keep], bound[keep]
    steps = np.full(len(X), -1)
    inT = np.all((X >= TARGET_2.lo) & (X <= TARGET_2.hi), axis=1)
    steps[inT] = 0
    left_safe = 0
    for k in range(1, int(bound.max()) + 1):
        act = steps < 0
        if not act.any():
            break
        u = ctrl.reach_input(X[act])[:, 0]
        assert np.all(np.isfinite(u)), "a related winning state outside the target has a mode"
        X[act] = np.where((u == 2)[:, None], flows[1](X[act]), flows[0](X[act]))
        left_safe += int(np.sum(~np.all((X >= SAFE_2.lo) & (X <= SAFE_2.hi), axis=1)))
        steps[act & np.all((X >= TARGET_2.lo) & (X <= TARGET_2.hi), axis=1)] = k
    out = {
        "eta": m.eta, "C": int(Cs.sum()), "C_rounds": rC.iterations,
        "C_winning": int(rC.winning.sum()), "C_max_value": int(rC.value[rC.winning].max()),
        "E": int(Es.sum()), "E_rounds": rE.iterations, "E_winning": int(rE.winning.sum()),
        "E_max_value": int(rE.value[rE.winning].max()), "status": ctrl.guarantee.status,
        "runs": len(X), "reached": int(np.sum(steps >= 0)),
        "within_bound": int(np.sum((steps >= 0) & (steps <= bound))),
        "left_safe": left_safe, "mean_steps": float(steps[steps >= 0].mean()),
        "mean_bound": float(bound.mean()),
    }  # fmt: skip
    return out


def main():
    s, p = safety_part(), PRINTED["safety"]
    print(
        f"Safety, tau = 1, eps = 0.05, eta = {s['eta']:.6g}: lattice points in C_eps(O_s) "
        f"{s['C']} (printed {p['C']}), in E_eps(O_s) {s['E']} (printed {p['E']})"
    )
    print(
        f"  maximal safety fixed point: C_eps {s['C_rounds']} rounds (printed {p['C_rounds']}), "
        f"{s['C_winning']} winning; E_eps {s['E_rounds']} rounds (printed {p['E_rounds']}), "
        f"{s['E_winning']} winning; controller guarantee {s['status']}"
    )
    print(
        f"  lazy closed loop, 300 periods of the exact flow: related throughout "
        f"{s['loop_related']}, inside O_s {s['loop_inside']}, {s['loop_switches']} switches"
    )
    r, p = reach_part(), PRINTED["reach"]
    print(
        f"Reachability, tau = 0.5, eps = 0.1, eta = {r['eta']:.6g}: lattice points in "
        f"C_eps(O_s) {r['C']} (printed {p['C']}), in E_eps(O_s) {r['E']} (printed {p['E']})"
    )
    print(
        f"  time-optimal fixed point: C_eps {r['C_rounds']} rounds, largest value "
        f"{r['C_max_value']} (printed {p['C_rounds']} iterations), {r['C_winning']} winning; "
        f"E_eps {r['E_rounds']} rounds, largest value {r['E_max_value']} (printed "
        f"{p['E_rounds']}), {r['E_winning']} winning; controller guarantee {r['status']}"
    )
    print(
        f"  closed loops of the exact flow under (4.2): {r['reached']} of {r['runs']} reach O_t, "
        f"{r['within_bound']} within the bound (4.3), {r['left_safe']} leave O_s; mean "
        f"{r['mean_steps']:.2f} steps against a mean bound of {r['mean_bound']:.2f}"
    )


if __name__ == "__main__":
    main()
