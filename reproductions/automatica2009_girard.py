"""Girard and Pappas, "Hierarchical control system design using approximate simulation",
Automatica 45(2), 566-571, 2009, Sec. 5, recomputed with ``ddma.hierarchical_control``.

1. **Abstraction (Sec. 5).** For the planar robot y''' = u (k = 2, r = 3) the abstraction
   map P^T = [I 0 0] gives, by Thm. 4, F = 0, Q = 0, H = I and G = [Pi B, Pi A D] whose image
   is R^2, i.e. the abstract system w' = v (the paper's G' = I_2 after the change of input).
   The general chain y^(r) + sum alpha_i y^(i) = u with a real root lambda of the
   characteristic polynomial and P^T = [I, lambda I, ..., lambda^(r-1) I] gives F = lambda I
   (checked on r = 3, roots -1, -2, -3).
2. **The paper's interface (17)**: u = 26.0 v - 13.3 y'' - 52.3 y' - 52.0 (y - w) with
   gamma(nu) = 2.128 nu. The paper prints K and R but not M and lambda. ddma searches M for
   the printed K and R = 26 (fixed): a checked M with gamma <= 2.128 exists (rate and gain
   printed), so the paper's numbers are consistent with Thm. 2. Prop. 1's R for that M is
   printed too.
3. **Tighter gains with the same K**: ddma's SDP over (M, R) at each rate (Prop. 1 R) and the
   Lyapunov variant. The paper notes the design of gamma is not optimised (Remark 1).
4. **Fig. 2-3 (illustration)**: the corridor geometry is not printed; ddma drives the abstract
   robot at speed nu = 0.235 (gamma(nu) = 0.5 with the paper's gain) along a polyline of its
   own (five legs, four turns) and runs the concrete robot through the paper's interface.
   The largest ||y - w|| along the run stays below 0.5 (Thm. 1). On a straight leg at speed
   nu, (17) settles at y - w = (26.0 - 52.3) v / 52.0, so ||y - w|| = 0.119 on every leg,
   whatever the corridor; the paper's Fig. 3 shows about 0.3-0.47 on its legs, which (17)
   with nu = 0.235 cannot produce (literature erratum, minor: the figure was presumably made
   with another interface or speed; the theorem and the bound are unaffected).
5. **Prop. 2**: the bound on ||u||_inf for that run, and the largest input seen.

Run: ``python reproductions/automatica2009_girard.py [--plot FILE]`` (needs CVXPY for items 2-3:
``pip install ddma[sdp]``; without it only items 1, 4-5 with the Lyapunov variant run).
"""

from __future__ import annotations

import sys

import numpy as np

from ddma.certificates import sdp_available
from ddma.core import Box, ContinuousTime, LinearSystem
from ddma.hierarchical_control import abstract_system, simulate, simulation_function

PAPER_K = np.array([[-52.0, -52.3, -13.3]])  # (17): gains on y - w, y', y''
PAPER_R = 26.0
PAPER_GAIN = 2.128
NU = 0.235
#: ddma's illustrative polyline (the paper's corridor is not printed)
WAYPOINTS = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 2.5], [8.0, 2.5], [8.0, 1.0], [9.5, 1.0]])


def _free(n):
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def chain(alphas, k):
    """The chain y^(r) + sum alpha_i y^(i) = u, y in R^k, as a continuous-time LinearSystem
    (Sec. 5)."""
    r = len(alphas)
    Ik, Z = np.eye(k), np.zeros((k, k))
    A = np.zeros((r * k, r * k))
    for i in range(r - 1):
        A[i * k : (i + 1) * k, (i + 1) * k : (i + 2) * k] = Ik
    for i, a in enumerate(alphas):
        A[(r - 1) * k :, i * k : (i + 1) * k] = -a * Ik
    B = np.vstack([Z] * (r - 1) + [Ik])
    C = np.hstack([Ik] + [Z] * (r - 1))
    return LinearSystem(
        A=A, B=B, C=C, state_space=_free(r * k), input_space=_free(k), time=ContinuousTime()
    )


def robot():
    """y''' = u, k = 2, and its abstraction for P^T = [I 0 0] (Thm. 4)."""
    s = chain([0.0, 0.0, 0.0], 2)
    P = np.vstack([np.eye(2), np.zeros((4, 2))])
    return s, P, abstract_system(s, P)


def general_chain():
    """y''' + 11 y'' + 6... with roots -1, -2, -3 and the real root lambda = -1."""
    lam = -1.0
    coeffs = np.poly([-1.0, -2.0, -3.0])  # s^3 + 6 s^2 + 11 s + 6
    s = chain(coeffs[::-1][:3], 2)  # alpha_0, alpha_1, alpha_2
    P = np.vstack([np.eye(2), lam * np.eye(2), lam**2 * np.eye(2)])
    am = abstract_system(s, P)
    return lam, am


def paper_interface():
    """A checked M for the paper's K and R = 26: the smallest gain over rates (SDP)."""
    s, P, am = robot()
    K = np.kron(PAPER_K, np.eye(2))
    rates = np.linspace(0.3, 1.45, 24)
    d = simulation_function(
        s, am.system, P, am.Q, K=K, R=PAPER_R * np.eye(2), method="sdp", rates=rates
    )
    # Prop. 1's R for the M that gives the paper's gain: the first rate whose gain <= 2.128
    ok = [(lam, g) for lam, g in d.tried if g <= PAPER_GAIN]
    return d, ok


def tighter():
    """Prop. 1 R, same K: SDP and Lyapunov variants."""
    s, P, am = robot()
    K = np.kron(PAPER_K, np.eye(2))
    out = {"lyapunov": simulation_function(s, am.system, P, am.Q, K=K, method="lyapunov")}
    if sdp_available():
        out["sdp"] = simulation_function(s, am.system, P, am.Q, K=K, method="sdp")
    return out


def run_path(design, nu=NU, waypoints=WAYPOINTS, speed_tol=1e-3):
    """Drive the abstract robot along ``waypoints`` at speed ``nu`` (unit direction times
    nu, switching at each waypoint) from y(0) = w(0) = waypoints[0], y' = y'' = 0 (V(0) = 0)."""
    legs = np.diff(waypoints, axis=0)
    lens = np.linalg.norm(legs, axis=1)
    times = np.concatenate([[0.0], np.cumsum(lens / nu)])

    def v(t, xh):
        i = int(np.searchsorted(times, t, side="right") - 1)
        if i >= len(legs):
            return np.zeros(2)
        return nu * legs[i] / lens[i]

    x0 = np.concatenate([waypoints[0], np.zeros(4)])
    out = simulate(design, x0, waypoints[0], v, float(times[-1]) + 5.0, n_eval=6001)
    out["turn_times"] = times[1:-1]
    return out


def main(argv):
    plot = None
    if "--plot" in argv:
        plot = argv[argv.index("--plot") + 1]
    s, P, am = robot()
    print(
        "Sec. 5 robot y''' = u: Thm. 4 with P^T = [I 0 0]: F = %s, Q = %s, H = I: %s, "
        "image of G = R^%d (paper w' = v)"
        % (
            np.round(am.F, 12).tolist(),
            np.round(am.Q, 12).tolist(),
            bool(np.allclose(am.H, np.eye(2))),
            am.G.shape[1],
        )
    )
    lam, gc = general_chain()
    print(
        f"  general chain (roots -1, -2, -3), lambda = {lam:g}: F = lambda I: "
        f"{bool(np.allclose(gc.F, lam * np.eye(2)))}, Q = 0: {gc.invariant}"
    )
    if sdp_available():
        d, ok = paper_interface()
        lam0, g0 = ok[0] if ok else (float("nan"), float("nan"))
        print(
            "Paper's interface (17), K = [52.0 52.3 13.3], R = 26 fixed: checked M with "
            f"gamma <= {PAPER_GAIN} from rate {lam0:.3f} (gain {g0:.3f}); "
            f"smallest gain {d.function.gain:.3f} at rate {d.function.rate:.3f}"
        )
    else:
        print("Paper's interface (17): skipped (needs CVXPY)")
    t = tighter()
    for k, dd in t.items():
        f = dd.function
        print(
            f"  same K, Prop. 1 R ({k}): gain {f.gain:.3f} at rate {f.rate:.3f}, "
            f"R = {f.interface.R[0, 0]:.2f}; nu for gamma = 0.5: {0.5 / f.gain:.3f} "
            f"(paper {NU})"
        )
    # the run with the paper's interface (given M from the SDP if available, else Lyapunov)
    if sdp_available():
        lam_p = ok[0][0]
        dp = simulation_function(
            s, am.system, P, am.Q, K=np.kron(PAPER_K, np.eye(2)), R=PAPER_R * np.eye(2),
            method="sdp", rate=lam_p,
        )  # fmt: skip
    else:
        dp = t["lyapunov"]
    r = run_path(dp)
    err = np.linalg.norm(r["y"] - r["y_hat"], axis=1)
    bound = dp.function.output_bound(NU)
    print(
        f"Fig. 2-3 (ddma's polyline, nu = {NU}): max ||y - w|| = {err.max():.3f} "
        f"<= gamma(nu) = {bound:.3f} (paper: bound 0.5, 'quite tight')"
    )
    steady = abs(PAPER_R - 52.3) * NU / 52.0
    print(
        f"  steady ||y - w|| on a straight leg under (17): |26.0 - 52.3| nu / 52.0 = "
        f"{steady:.3f} (Fig. 3 of the paper: about 0.3-0.47 on its legs)"
    )
    ub = dp.function.input_bound(NU)
    print(
        f"Prop. 2: ||u||_inf <= {ub:.2f}; largest input in the run "
        f"{np.linalg.norm(r['u'], axis=1).max():.2f}"
    )
    if plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].plot(r["y_hat"][:, 0], r["y_hat"][:, 1], "--", label="abstract w")
        ax[0].plot(r["y"][:, 0], r["y"][:, 1], label="concrete y")
        ax[0].set_aspect("equal")
        ax[0].legend()
        ax[1].plot(r["t"], err)
        ax[1].axhline(bound, color="k", lw=0.8)
        for tt in r["turn_times"]:
            ax[1].axvline(tt, color="grey", lw=0.5)
        ax[1].set_xlabel("t")
        ax[1].set_ylabel("||y - w||")
        fig.tight_layout()
        fig.savefig(plot)


if __name__ == "__main__":
    main(sys.argv[1:])
