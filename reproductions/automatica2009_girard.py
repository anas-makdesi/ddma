"""Girard and Pappas, "Hierarchical control system design using approximate simulation",
Automatica 45(2), 566-571, 2009, Sec. 5, recomputed with ``ddma.methods.hierarchical_control``.

1. **Abstraction (Sec. 5).** For the planar robot y''' = u (k = 2, r = 3) the abstraction
   map P^T = [I 0 0] gives, by Thm. 4, F = 0, Q = 0, H = I and G = [Pi B, Pi A D] whose image
   is R^2, i.e. the abstract system w' = v (the paper's G' = I_2 after the change of input).
   The general chain y^(r) + sum alpha_i y^(i) = u with a real root lambda of the
   characteristic polynomial and P^T = [I, lambda I, ..., lambda^(r-1) I] gives F = lambda I
   (checked on r = 3, roots -1, -2, -3).
2. **The paper's interface (17)**: u = 26.0 v - 13.3 y'' - 52.3 y' - 52.0 (y - w) with
   gamma(nu) = 2.128 nu. The paper prints K and R but not M and lambda. ddma searches M for
   the printed K and R = 26 (fixed): a checked M with gamma <= 2.128 exists (rate and gain
   printed), so the printed numbers agree with Thm. 2.
3. **Prop. 1 R with the same K** (SDP and Lyapunov variants): a much smaller gain, for the
   printed K only (see item 4).
4. **Fig. 2-3**: the corridor geometry is not printed; ddma drives the abstract robot at
   speed nu = 0.235 along a polyline of its own and runs the concrete robot through the
   interface. On a straight leg at speed nu, (17) as printed settles at
   ||y - w|| = |26.0 - 52.3| nu / 52.0 = 0.119 whatever the corridor, but Fig. 3 shows legs at
   0.41-0.465 and the text calls the bound 0.5 "quite tight". With the gains on (y - w) and
   y'' swapped (52.0 and 13.3; independent math review of ddma PR for this method) the steady
   error is |26.0 - 52.3| nu / 13.3 = 0.465, the closed loop has the slow poles
   -0.51 +- 0.02i that match the slow recovery of Fig. 3, and a checked M with
   gamma <= 2.128 exists near lambda = 0.47 (2.128 = 1/0.47). So (17) is most likely misprinted
   (52.0 and 13.3 transposed; literature erratum, minor). With the swapped K, gamma >= 1/lambda
   > 1.96 for every M (CB = 0, M >= C^T C), so Prop. 1 cannot improve on the paper's design.
5. **Prop. 2**: the bound on ||u||_inf for the run, and the largest input seen.

Run: ``python reproductions/automatica2009_girard.py [--plot FILE]`` (needs CVXPY for items 2-3:
``pip install ddma[sdp]``; without it only items 1, 4-5 with the Lyapunov variant run).
"""

from __future__ import annotations

import sys

import numpy as np

from ddma.core import Box, ContinuousTime, LinearSystem
from ddma.methods.hierarchical_control import abstract_system, simulate, simulation_function
from ddma.numerics.certificates import sdp_available

PAPER_K = np.array([[-52.0, -52.3, -13.3]])  # (17) as printed: gains on y - w, y', y''
#: (17) with the gains on y - w and y'' swapped: the reading that reproduces Fig. 3
SWAPPED_K = np.array([[-13.3, -52.3, -52.0]])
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
    """y''' + 6 y'' + 11 y' + 6 y = u (roots -1, -2, -3) and the real root lambda = -1."""
    lam = -1.0
    coeffs = np.poly([-1.0, -2.0, -3.0])  # s^3 + 6 s^2 + 11 s + 6
    s = chain(coeffs[::-1][:3], 2)  # alpha_0, alpha_1, alpha_2
    P = np.vstack([np.eye(2), lam * np.eye(2), lam**2 * np.eye(2)])
    am = abstract_system(s, P)
    return lam, am


def paper_interface(K1=PAPER_K, rates=None):
    """A checked M for the gain row ``K1`` (per axis) and R = 26 fixed: gains over rates
    (SDP)."""
    s, P, am = robot()
    K = np.kron(K1, np.eye(2))
    if rates is None:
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
            "Paper's interface (17) as printed, K = [52.0 52.3 13.3], R = 26 fixed: checked M "
            f"with gamma <= {PAPER_GAIN} from rate {lam0:.3f} (gain {g0:.3f}); "
            f"smallest gain {d.function.gain:.3f} at rate {d.function.rate:.3f}"
        )
        ds, oks = paper_interface(SWAPPED_K, rates=np.linspace(0.3, 0.5, 21))
        print(
            "  (17) with 52.0 and 13.3 swapped, R = 26 fixed: smallest gain "
            f"{ds.function.gain:.3f} at rate {ds.function.rate:.3f} "
            f"(<= {PAPER_GAIN}: {bool(oks)}; 1/lambda bound: {1 / ds.function.rate:.3f})"
        )
    else:
        print("Paper's interface (17): skipped (needs CVXPY)")
    t = tighter()
    for k, dd in t.items():
        f = dd.function
        print(
            f"  printed K, Prop. 1 R ({k}): gain {f.gain:.3f} at rate {f.rate:.3f}, "
            f"R = {f.interface.R[0, 0]:.2f}; nu for gamma = 0.5: {0.5 / f.gain:.3f} "
            f"(paper {NU}; for the printed K only)"
        )
    how = "sdp" if sdp_available() else "lyapunov"
    for name, K1 in (("printed", PAPER_K), ("swapped", SWAPPED_K)):
        Kf = np.kron(K1, np.eye(2))
        poles = np.sort_complex(np.linalg.eigvals(s.A[::2, ::2] + s.B[::2, :1] @ K1))
        dp = simulation_function(
            s, am.system, P, am.Q, K=Kf, R=PAPER_R * np.eye(2), method=how,
            rates=np.linspace(0.1, 0.95, 18) * -poles.real.max(),
        )  # fmt: skip
        r = run_path(dp)
        err = np.linalg.norm(r["y"] - r["y_hat"], axis=1)
        bound = dp.function.output_bound(NU)
        legs = abs(PAPER_R - 52.3) * NU / -K1[0, 0]
        print(
            f"Fig. 2-3 ({name} gains, ddma's polyline, nu = {NU}): poles "
            + ", ".join(f"{z.real:.2f}{z.imag:+.2f}i" for z in poles)
            + f"; steady ||y - w|| on a leg {legs:.3f}; max ||y - w|| = {err.max():.3f} "
            f"<= gamma(nu) = {bound:.3f} ({how} M, R = 26)"
        )
        print(
            f"  Prop. 2: ||u||_inf <= {dp.function.input_bound(NU):.2f}; largest input in the "
            f"run {np.linalg.norm(r['u'], axis=1).max():.2f}"
        )
    print("  Fig. 3 of the paper: legs at about 0.41-0.465, dips 0.31-0.33")
    if plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].plot(r["y_hat"][:, 0], r["y_hat"][:, 1], "--", label="abstract w")
        ax[0].plot(r["y"][:, 0], r["y"][:, 1], label="concrete y")
        ax[0].set_aspect("equal")
        ax[0].legend()
        ax[1].plot(r["t"], err)
        ax[1].axhline(bound, color="k", lw=0.8)  # last run: swapped gains
        for tt in r["turn_times"]:
            ax[1].axvline(tt, color="grey", lw=0.5)
        ax[1].set_xlabel("t")
        ax[1].set_ylabel("||y - w||")
        fig.tight_layout()
        fig.savefig(plot)


if __name__ == "__main__":
    main(sys.argv[1:])
