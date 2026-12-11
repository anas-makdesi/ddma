"""Harapanahalli, Jafarpour and Coogan, ADHS 2024, "immrax: A Parallelizable and Differentiable
Toolbox for Interval Analysis and Mixed Monotone Reachability in JAX"
([harapanahalli2024immrax]), recomputed with ``ddma.numerics.interval`` and
``ddma.methods.embedding``.

1. **Example 8, Table 1.** Natural, Jacobian-based and mixed Jacobian-based inclusion
   functions (Props. 4, 5, 7; centre 0, permutation (1, 2)) of
   f(x1, x2) = ((x1 + x2)^2, x1 + x2 + 2 x1 x2) on [-0.1, 0.1]^2. The source prints
   [0, 0.04] x [-0.22, 0.22], [-0.08, 0.08] x [-0.24, 0.24] and
   [-0.06, 0.06] x [-0.24, 0.24]. The listing next to the table computes
   x[0] + x[1] + 2*x[1]*x[2] for the second output; JAX clamps the out-of-range index 2 to
   1, so the code evaluates x1 + x2 + 2 x2 x2. The table matches that function (all
   three rows, also checked with immrax 0.3.8 itself); for the printed f the mixed row
   is [-0.06, 0.06] x [-0.22, 0.22] (literature errata). Runtimes are not reproduced.

2. **Pendulum, Sec. 4.2, Fig. 1, Fig. 3.** Damped pendulum (4), m = 0.15, l = 0.5,
   b = 0.1, g = 9.81, multiplicative input disturbance w in [-0.02, 0.02], closed loop
   u = K (x - x_nom) + u_ff with the closed-loop inclusion function (6) and the
   continuous-time embedding (2), Euler steps of dt = 0.05 to t = 3.25 (66 steps), target
   theta in [pi - pi/36, pi + pi/36], omega in [-0.1, 0.1] from step Ne = 60 on. The source
   reports that IPOPT (100 iterations, MA57) found u_ff, K "satisfying all constraints with
   a tolerance of -1.40e-4". The paper does not print the solution; this script uses
   u_ff and K from the output of the source's notebook (immrax 0.3.8 sdist,
   docs/jupyter_execute/examples/pendulum/pendulum.ipynb; 8 printed digits) and recomputes
   the smallest constraint value with the source's construction (variant "published").
   Findings (literature errata): IPOPT stopped at its iteration limit (log in the same
   notebook: "Maximum Number of Iterations Exceeded", dual infeasibility 4.3), so the
   solution is not shown to be a local optimum and the target constraints are violated by 1.4e-4
   (the embedding's bound leaves the target box); the closed-loop formula (6) is not an
   inclusion function in general (App. B applies Prop. 7(i) at u = pi(x) outside the
   degenerate input box, and the embedding evaluates it on box faces that need not contain
   x_nom), with a counterexample printed below; and Euler steps of the embedding do not
   bound the flow. ddma's corrected closed-loop inclusion (new, reviewed, R-0035) is
   evaluated on the same solution, and true closed-loop trajectories (RK4, 40 substeps per
   step, disturbances held constant per step) are checked against both tubes.

3. **Vehicle with a neural-network controller, Sec. 4.1, Table 2, Fig. 2:** not
   reproduced. The network weights (100r100r2) are not distributed with the paper or the
   immrax package, and Table 2 reports runtimes on the authors' hardware.

Run:  python reproductions/adhs2024_immrax.py [--plot]
"""

from __future__ import annotations

import sys

import numpy as np

from ddma.methods.embedding import (
    EmbeddingSystem,
    LinearFeedbackInclusion,
    jacobian_inclusion,
    mixed_jacobian_inclusion,
    natural_inclusion,
)

# ---------------------------------------------------------------- 1. Example 8


def ex8_printed(x, u, w):
    """f of Example 8 as printed: ((x1 + x2)^2, x1 + x2 + 2 x1 x2)."""
    x1, x2 = x[:, 0], x[:, 1]
    return np.stack([(x1 + x2) ** 2, x1 + x2 + 2 * x1 * x2], axis=1)


def ex8_printed_jac(x, u, w):
    """Jacobian of :func:`ex8_printed`."""
    x1, x2 = x[:, 0], x[:, 1]
    s = 2 * (x1 + x2)
    return np.stack([np.stack([s, s], axis=1), np.stack([1 + 2 * x2, 1 + 2 * x1], axis=1)], axis=1)


def ex8_code(x, u, w):
    """f as the source's listing computes it (index 2 clamped to 1): x1 + x2 + 2 x2 x2."""
    x1, x2 = x[:, 0], x[:, 1]
    return np.stack([(x1 + x2) ** 2, x1 + x2 + 2 * x2 * x2], axis=1)


def ex8_code_jac(x, u, w):
    """Jacobian of :func:`ex8_code` as autodiff writes it (2 x2 + 2 x2 for d/dx2)."""
    x1, x2 = x[:, 0], x[:, 1]
    s = 2 * (x1 + x2)
    one = 1 + 0 * x1
    return np.stack(
        [np.stack([s, s], axis=1), np.stack([one, 1 + 2 * x2 + 2 * x2], axis=1)], axis=1
    )


TABLE1 = {
    "natural": ([0, -0.22], [0.04, 0.22]),
    "jacobian": ([-0.08, -0.24], [0.08, 0.24]),
    "mixed_jacobian": ([-0.06, -0.24], [0.06, 0.24]),
}


def table1(which: str = "code"):
    """Bounds of the three inclusion functions of Example 8 on [-0.1, 0.1]^2."""
    f, J = (ex8_code, ex8_code_jac) if which == "code" else (ex8_printed, ex8_printed_jac)
    lo, hi = -0.1 * np.ones(2), 0.1 * np.ones(2)
    out = {}
    for F in (
        natural_inclusion(f, 2),
        jacobian_inclusion(f, J, 2, center=np.zeros(2)),
        mixed_jacobian_inclusion(f, J, 2, center=np.zeros(2), permutation=[0, 1]),
    ):
        a, b = F(lo, hi)
        out[F.name] = (a[0], b[0])
    return out


# ---------------------------------------------------------------- 2. pendulum

G, M, L, B = 9.81, 0.15, 0.5, 0.1
DT, T_E, T_F = 0.05, 3.0, 3.25
NE = round(T_E / DT)  # 60
N = round(T_F / DT) + 1  # 66
W_BOX = ([-0.02], [0.02])
TARGET_LO = np.array([np.pi - 10 * np.pi / 360, -0.1])
TARGET_HI = np.array([np.pi + 10 * np.pi / 360, 0.1])

# from the source's notebook output (immrax 0.3.8), 8 printed digits
U_FF = np.array([
    -0.06233343, -0.0666771, -0.06254942, -0.05261426, -0.0353426, -0.0111303,
    -0.00681361, 0.02923769, 0.06121546, 0.05716339, 0.09016525, 0.12430726,
    0.15690694, 0.18333536, 0.20098078, 0.20719559, 0.20074864, 0.18099523,
    0.14794037, 0.10225266, 0.04525568, -0.00929336, -0.08109409, -0.15420389,
    -0.20200888, -0.27202901, -0.33695388, -0.38967078, -0.4254703, -0.44053733,
    -0.43283384, -0.40175101, -0.34796937, -0.27305095, -0.17894583, -0.06766852,
    0.05264748, 0.19070078, 0.33686261, 0.47115414, 0.61887755, 0.75252526,
    0.8604839, 0.93080056, 0.95746499, 0.94144209, 0.89036706, 0.81600452,
    0.73015123, 0.6416791, 0.55738905, 0.47822694, 0.40607225, 0.33948423,
    0.27704514, 0.21643875, 0.15489317, 0.08883818, 0.01470794, -0.06205491,
    -0.173182, 0.03346078, 0.03335895, 0.02438117, 0.00528881, -0.0138604,
])  # fmt: skip
K_GAIN = np.array([[0.04053638, -0.74380821]])
REPORTED_TOL = -1.40e-4


def pendulum_f(x, u, w):
    """Vector field (4): (omega, ((1 + w) u - b omega) / (m l^2) - (g / l) sin theta)."""
    return np.stack(
        [x[:, 1], ((1 + w[:, 0]) * u[:, 0] - B * x[:, 1]) / (M * L**2) - (G / L) * np.sin(x[:, 0])],
        axis=1,
    )


def pendulum_jac(x, u, w):
    """Jacobian of (4) in (theta, omega, u, w)."""
    z = 0 * x[:, 0]
    r1 = np.stack([z, z + 1, z, z], axis=1)
    r2 = np.stack(
        [-(G / L) * np.cos(x[:, 0]), z - B / (M * L**2), (1 + w[:, 0]) / (M * L**2),
         u[:, 0] / (M * L**2)], axis=1,
    )  # fmt: skip
    return np.stack([r1, r2], axis=1)


def nominal(u_ff=U_FF):
    """Undisturbed Euler nominal trajectory x_nom(t_k), k = 0..N (w_nom = 0)."""
    x = np.zeros((N + 1, 2))
    for k in range(N):
        x[k + 1] = x[k] + DT * pendulum_f(x[k : k + 1], u_ff[k].reshape(1, 1), np.zeros((1, 1)))[0]
    return x


def pendulum_tube(variant: str = "published", u_ff=U_FF, K=K_GAIN):
    """Euler steps of the closed-loop embedding as in the source: (lo, hi) of shape (N, 2),
    the boxes at t_1 .. t_N (the source's rollout output)."""
    lf = LinearFeedbackInclusion(pendulum_f, pendulum_jac, 2, 1, 1, K, variant=variant)
    xn = nominal(u_ff)
    lo, hi = np.zeros((1, 2)), np.zeros((1, 2))
    out_lo, out_hi = np.zeros((N, 2)), np.zeros((N, 2))
    for k in range(N):
        emb = EmbeddingSystem(lf.at(xn[k], [u_ff[k]], [0.0]), time="continuous", tau=DT,
                              W=W_BOX, method="euler", substeps=1)  # fmt: skip
        d_lo, d_hi = emb.field(lo, hi)
        lo, hi = lo + DT * d_lo, hi + DT * d_hi
        out_lo[k], out_hi[k] = lo[0], hi[0]
    return out_lo, out_hi


def euler_map(x, u, w):
    """The Euler-discretized pendulum g(x, u, w) = x + dt f(x, u, w)."""
    return x + DT * pendulum_f(x, u, w)


def euler_map_jac(x, u, w):
    """Jacobian of :func:`euler_map` in (theta, omega, u, w): [I 0 0] + dt J_f."""
    J = pendulum_jac(x, u, w) * DT
    J[:, 0, 0] = J[:, 0, 0] + 1
    J[:, 1, 1] = J[:, 1, 1] + 1
    return J


def euler_map_tube(u_ff=U_FF, K=K_GAIN):
    """Discrete-time embedding of the Euler-discretized closed loop (corrected closed-loop
    inclusion of g, applied to the whole box each step): (lo, hi) of shape (N, 2)."""
    lf = LinearFeedbackInclusion(euler_map, euler_map_jac, 2, 1, 1, K, variant="corrected")
    xn = nominal(u_ff)
    lo, hi = np.zeros((1, 2)), np.zeros((1, 2))
    out_lo, out_hi = np.zeros((N, 2)), np.zeros((N, 2))
    for k in range(N):
        emb = EmbeddingSystem(lf.at(xn[k], [u_ff[k]], [0.0]), time="discrete", W=W_BOX)
        lo, hi = emb.successor(lo, hi)
        out_lo[k], out_hi[k] = lo[0], hi[0]
    return out_lo, out_hi


def constraint_min(lo, hi):
    """Smallest value of the source's inequality constraints (>= 0 means satisfied)."""
    c = np.concatenate([(lo[NE:] - TARGET_LO).ravel(), (TARGET_HI - hi[NE:]).ravel()])
    return float(c.min())


def closed_loop_samples(model: str = "euler", n: int = 200, substeps: int = 40, seed: int = 0,
                        u_ff=U_FF, K=K_GAIN):  # fmt: skip
    """Closed-loop states at t_1 .. t_N (n, N, 2), with w constant per step (random in W;
    the first two runs use w = -0.02 and +0.02 throughout, the next 18 random extremes).

    - ``model="euler"``: the Euler-discretized pendulum x+ = x + dt f(x, u, w),
      u = K (x - x_nom) + u_ff (the model the source's rollout and optimization use);
    - ``model="ct"``: the continuous-time pendulum (4) (RK4, ``substeps`` steps per dt),
      u = K (x(t) - x_nom(t)) + u_ff(t_k) with x_nom the continuous-time nominal trajectory
      under the same feedforward (so w = 0 gives x = x_nom).
    """
    rng = np.random.default_rng(seed)
    W = rng.uniform(-0.02, 0.02, (n, N))
    W[0], W[1] = -0.02, 0.02
    W[2:20] = rng.choice([-0.02, 0.02], (18, N))
    out = np.zeros((n, N, 2))
    if model == "euler":
        xn = nominal(u_ff)
        x = np.zeros((n, 2))
        for k in range(N):
            u = (x - xn[k]) @ K.T + u_ff[k]
            x = x + DT * pendulum_f(x, u, W[:, k : k + 1])
            out[:, k] = x
        return out
    h = DT / substeps
    z = np.zeros((n, 4))  # (x, x_nom)

    def rhs(z, k, w):
        x, xn = z[:, :2], z[:, 2:]
        u = (x - xn) @ K.T + u_ff[k]
        return np.hstack(
            [pendulum_f(x, u, w), pendulum_f(xn, np.full((len(z), 1), u_ff[k]), 0 * w)]
        )

    for k in range(N):
        w = W[:, k : k + 1]
        for _ in range(substeps):
            k1 = rhs(z, k, w)
            k2 = rhs(z + h / 2 * k1, k, w)
            k3 = rhs(z + h / 2 * k2, k, w)
            k4 = rhs(z + h * k3, k, w)
            z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[:, k] = z[:, :2]
    return out


def _ct_nominal_end():
    """State of the undisturbed continuous-time pendulum (4) under u_ff at t = 3.25."""
    return _ct_nominal()[-1]


def _ct_nominal(substeps: int = 40):
    x = np.zeros((1, 2))
    h = DT / substeps
    out = np.zeros((N, 2))
    for k in range(N):
        u, w = np.array([[U_FF[k]]]), np.zeros((1, 1))
        for _ in range(substeps):
            k1 = pendulum_f(x, u, w)
            k2 = pendulum_f(x + h / 2 * k1, u, w)
            k3 = pendulum_f(x + h / 2 * k2, u, w)
            k4 = pendulum_f(x + h * k3, u, w)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[k] = x[0]
    return out


def counterexample():
    """A box, nominal point, disturbance and state where the published closed-loop formula
    (6) misses the true closed-loop derivative (found by random search, seed 0)."""
    x_nom = np.array([-2.62316773, -2.3836049])
    u_ff = -0.9037063934201592
    lo = np.array([-2.62997915, -2.65326824])
    hi = np.array([-2.58762496, -2.12146624])
    rng = np.random.default_rng(1)
    X = np.vstack([np.array(np.meshgrid(*[np.linspace(lo[i], hi[i], 41) for i in range(2)]))
                   .reshape(2, -1).T, rng.uniform(lo, hi, (2000, 2))])  # fmt: skip
    worst = None
    for variant in ("published", "corrected"):
        F = LinearFeedbackInclusion(pendulum_f, pendulum_jac, 2, 1, 1, K_GAIN, variant=variant)
        f_lo, f_hi = F.at(x_nom, [u_ff], [0.0])(lo, hi, w_lo=[-0.02], w_hi=[0.02])
        best = (0.0, None, None)
        for w in (-0.02, 0.02):
            U = (X - x_nom) @ K_GAIN.T + u_ff
            Y = pendulum_f(X, U, np.full((len(X), 1), w))
            gap = np.maximum(f_lo - Y, Y - f_hi).max(axis=1)
            i = int(np.argmax(gap))
            if gap[i] > best[0]:
                best = (float(gap[i]), X[i], w)
        if variant == "published":
            worst = (x_nom, u_ff, lo, hi, f_lo[0], f_hi[0], best)
        else:
            worst = worst + (best[0],)
    return worst


def _fmt(a, b):
    return " x ".join(f"[{x:.2f}, {y:.2f}]" for x, y in zip(a, b))


def main(plot: bool = False):
    print("Harapanahalli, Jafarpour and Coogan, ADHS 2024 (immrax)")
    print()
    print("Example 8, Table 1 (input [-0.1, 0.1]^2, centre 0, permutation (1, 2))")
    code, printed = table1("code"), table1("printed")
    for name, (rlo, rhi) in TABLE1.items():
        c, p = code[name], printed[name]
        print(f"  {name:15s} reported {_fmt(rlo, rhi)}")
        print(f"  {'':15s} code's f {_fmt(*c)}   printed f {_fmt(*p)}")
    print()
    print("Pendulum, Sec. 4.2 (u_ff, K from the source's notebook, Euler dt = 0.05)")
    lo_p, hi_p = pendulum_tube("published")
    lo_c, hi_c = pendulum_tube("corrected")
    lo_d, hi_d = euler_map_tube()
    print(f"  reported: constraints satisfied to a tolerance of {REPORTED_TOL:.2e}")
    print(
        f"  published construction (6): smallest constraint value {constraint_min(lo_p, hi_p):.4e}"
    )
    m_c = constraint_min(lo_c, hi_c)
    print(f"  corrected construction (R-0035): smallest constraint value {m_c:.4e}")
    print("  discrete-time embedding of the Euler map, corrected (R-0035): smallest constraint "
          f"value {constraint_min(lo_d, hi_d):.4e}")  # fmt: skip
    fin = lambda lo, hi: ", ".join(f"[{a:.4f}, {b:.4f}]" for a, b in zip(lo[-1], hi[-1]))  # noqa: E731
    print(f"  final box (t = 3.25), published: {fin(lo_p, hi_p)}")
    print(f"  final box (t = 3.25), corrected: {fin(lo_c, hi_c)}")
    print(f"  target box: {fin(TARGET_LO[None], TARGET_HI[None])}")
    tol = 1e-9
    for model, label in (("euler", "Euler-discretized pendulum"), ("ct", "pendulum (4), RK4")):
        S = closed_loop_samples(model)
        tubes = [("published", lo_p, hi_p), ("corrected", lo_c, hi_c)]
        if model == "euler":
            tubes.append(("discrete-time corrected", lo_d, hi_d))
        for name, lo, hi in tubes:
            out = (S < lo - tol) | (S > hi + tol)
            gap = np.maximum(lo - S, S - hi).max()
            print(f"  {label}: {int(out.any(axis=(1, 2)).sum())} of {S.shape[0]} closed-loop runs "
                  f"leave the {name} tube, largest excess {max(gap, 0):.2e}")  # fmt: skip
        if model == "ct":
            th, om = _ct_nominal_end()
            print(f"  pendulum (4) with w = 0 at t = 3.25: theta = {th:.3f}, omega = {om:.3f} "
                  f"(Euler nominal: theta = {nominal()[-1, 0]:.3f})")  # fmt: skip
    ce = counterexample()
    x_nom, u_ff, lo, hi, f_lo, f_hi, (gap, x, w), gap_c = ce
    print("  counterexample to (6) being an inclusion function:")
    print(
        f"    x_nom = ({x_nom[0]:.6f}, {x_nom[1]:.6f}), u_ff = {u_ff:.6f}, K = {K_GAIN[0].tolist()}"
    )
    print(f"    box [{lo[0]:.6f}, {hi[0]:.6f}] x [{lo[1]:.6f}, {hi[1]:.6f}], w in [-0.02, 0.02]")
    print(f"    (6) gives omega' in [{f_lo[1]:.4f}, {f_hi[1]:.4f}]; at x = ({x[0]:.6f}, "
          f"{x[1]:.6f}), w = {w}: true omega' outside by {gap:.4f}")  # fmt: skip
    print(f"    corrected construction on the same box: largest excess {gap_c:.1e}")
    print()
    print("Vehicle with a neural-network controller, Sec. 4.1, Table 2, Fig. 2: not reproduced")
    print("  (network weights not distributed; Table 2 reports runtimes on the authors' hardware)")
    if plot:
        _plot(lo_p, hi_p, lo_c, hi_c, S)


def _plot(lo_p, hi_p, lo_c, hi_c, S):  # pragma: no cover - figure only
    import matplotlib.pyplot as plt

    t = DT * np.arange(1, N + 1)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for j, (ax, lab) in enumerate(zip(axs, (r"$\theta$", r"$\dot\theta$"))):
        ax.fill_between(t, lo_c[:, j], hi_c[:, j], color="tab:orange", alpha=0.35,
                        label="corrected (R-0035)")  # fmt: skip
        ax.fill_between(t, lo_p[:, j], hi_p[:, j], color="tab:blue", alpha=0.45,
                        label="published (6)")  # fmt: skip
        for s in S[:30]:
            ax.plot(t, s[:, j], color="k", lw=0.4, alpha=0.5)
        ax.axhspan(TARGET_LO[j], TARGET_HI[j], xmin=(T_E - 0) / (T_F + 0.1), color="0.6", alpha=0.4)
        ax.set_xlabel("t")
        ax.set_ylabel(lab)
    axs[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig("adhs2024_pendulum.png", dpi=150)
    print("  figure: adhs2024_pendulum.png")


if __name__ == "__main__":
    main(plot="--plot" in sys.argv)
