"""Reduced models from data with a proven error bound, recomputed with
``ddma.methods.data_reduced_models``:

A. Samari, Nejati, Lavaei, "Model Order Reduction from Data with Certification", CDC 2025 (read as
   arXiv:2502.01094v1): motor, spacecraft, blood glucose, cart.
B. Samari, Sandberg, Johansson, Lavaei, "Data-Driven Model Order Reduction of Nonlinear Systems
   with Noisy Data", IEEE TAC 2026 (read as arXiv:2507.18131v2): inverter chain with 20 states,
   academic system with 12 states.
C. The same authors, "From Noisy Data to Hierarchical Control: A Model-Order-Reduction
   Framework", 2026 (arXiv:2603.25057v2): six states, discrete time, disturbance.

For each example: the printed numbers put into the printed formulas; then a design from ddma's own
data (the authors' data are not published) with the printed reduced model; then simulated runs
against the proven bound. The bound of A is false as printed (a square root is missing), so
it is also given in its corrected form.

Run: ``python reproductions/cdc2025_samari.py [A] [B] [C]``.
"""

from __future__ import annotations

import sys

import numpy as np

from ddma.core import Box
from ddma.methods.data_reduced_models import certified_reduced_model

# ------------------------------------------------------------------ systems of paper A

MOTOR_A = np.array(
    [
        [-18.925, 0, 0.22572, 80.823, 29.973],
        [0, -18.925, -80.823, 0.22572, 0.017978],
        [-0.22572, 80.823, -76.569, 0, -0.26957],
        [-80.823, -0.22572, 0, -76.569, -122.93],
        [29.973, 0.017978, 0.26957, 122.93, -194.95],
    ]
)
MOTOR_B = np.array([[5.3423, 0, 0.02, 6.8169, 4.5252], [0, -5.3423, 6.8169, -0.02, 0.003]]).T
MOTOR_P = np.array(
    [
        [0.0099, -0.0092, 0.0036, 0.0019, -0.0054],
        [-0.0092, 0.0110, -0.0067, -0.0020, 0.0046],
        [0.0036, -0.0067, 0.0099, 0.0020, -0.0018],
        [0.0019, -0.0020, 0.0020, 0.0023, -0.0018],
        [-0.0054, 0.0046, -0.0018, -0.0018, 0.0058],
    ]
)
CRAFT_A = np.array(
    [
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [-3.1623, 0.0017, -4.0404, 0.0022],
        [-0.0017, -3.1623, -0.0022, -4.0404],
    ]
)
CRAFT_B = np.array([[0.0, 0, 1, 0], [0, 0, 0, 1]]).T
CRAFT_P = 1e-6 * np.array(
    [
        [0.4622, -0.0556, 0.0762, -0.0158],
        [-0.0556, 0.4739, 0.0003, 0.0945],
        [0.0762, 0.0003, 0.0228, -0.0017],
        [-0.0158, 0.0945, -0.0017, 0.0296],
    ]
)
GLUCOSE_A = np.array(
    [
        [-1.73, 1.73, 0, 0, 0, 0, 0],
        [0.45, -3.15, 0, 0.90, 0.72, 1.06, 0],
        [0, 0.76, -0.76, 0, 0, 0, 0],
        [0, 0.08, 0.32, -0.76, 0, 0, 0],
        [0, 1.41, 0, 0, 1.19, 0, 0],
        [0, 1.41, 0, 0, 0, -1.87, 0.45],
        [0, 0, 0, 0, 0, 0.05, -0.46],
    ]
)
GLUCOSE_B = np.eye(7)[:, [1]]
GLUCOSE_P = np.array(
    [
        [0.0036, -0.0002, -0.0038, 0.0004, -0.0020, -0.0011, 0.0662],
        [-0.0002, 0.0006, 0.0016, 0.0003, 0.0024, -0.0016, -0.0453],
        [-0.0038, 0.0016, 0.0240, 0.0053, 0.0168, -0.0173, -0.5736],
        [0.0004, 0.0003, 0.0053, 0.0031, 0.0031, -0.0051, -0.1336],
        [-0.0020, 0.0024, 0.0168, 0.0031, 0.0201, -0.0153, -0.4722],
        [-0.0011, -0.0016, -0.0173, -0.0051, -0.0153, 0.0189, 0.4709],
        [0.0662, -0.0453, -0.5736, -0.1336, -0.4722, 0.4709, 14.6800],
    ]
)
CART_A = np.array(
    [
        [0, 1, 0, 0, 0, 0],
        [-1, -1, 19.6, 1, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [1, 1, -39.2, -2, 9.8, 1],
        [0, 0, 0, 0, 0, 1],
        [0, 0, 19.6, 1, -19.6, -2],
    ]
)
CART_B = np.array([[0.0, 1, 0, -1, 0, 0]]).T
CART_P = np.array(
    [
        [7.2436, 3.6926, 3.2721, 2.9688, 2.3036, 1.9298],
        [3.6926, 2.5014, 1.1149, 1.9590, 0.8084, 1.2664],
        [3.2721, 1.1149, 2.6025, 0.9937, 1.7212, 0.6680],
        [2.9688, 1.9590, 0.9937, 1.5670, 0.7002, 1.0204],
        [2.3036, 0.8084, 1.7212, 0.7002, 1.4650, 0.4834],
        [1.9298, 1.2664, 0.6680, 1.0204, 0.4834, 0.6772],
    ]
)


def col(*v):
    return np.array([v], float).T


# name, A, B, P, Theta, A_hat, B_hat, Xi, Psi, kappa_hat, bound of |u_hat|, samples, anchor rows
PAPER_A = [
    (
        "motor", MOTOR_A, MOTOR_B, MOTOR_P, col(0.2490, 0.2490, 0.0804, -0.1039, 0.0255),
        [[-1.0]], [[1.0]], col(2.2615, -2.0573), col(0.0045, -0.0037), 3.0, 10.0, 6, [0, 1],
    ),
    (
        "spacecraft", CRAFT_A, CRAFT_B, CRAFT_P,
        np.array([[1, 0, -1e-4, 0], [0, 1, 0, -1e-4]]).T,
        -1e-4 * np.eye(2), 0.1 * np.eye(2), np.array([[3.1619, -0.0017], [0.0017, 3.1619]]),
        np.array([[0.3313, 0.0256], [-0.0342, 0.3203]]), 5.0, 6 * 2**0.5, 10, [0, 1],
    ),
    (
        "glucose", GLUCOSE_A, GLUCOSE_B, GLUCOSE_P,
        col(0.1553, 0.1552, 0.1554, 0.0832, -0.1831, 0.1208, 0.0131),
        [[-0.001]], [[1.0]], [[0.3479]], [[-1.5911]], 1.5, 1.0, 250, [0],
    ),
    (
        "cart", CART_A, CART_B, CART_P, col(0.0501, -0.0001, 0, 0, 0, 0),
        [[-0.002]], [[1.0]], [[0.05]], [[0.2409]], 2.0, 1.0, 7, [0],
    ),
]  # fmt: skip


# --------------------------------------------------------------------------- simulation


def follow(f, model, u_max, rng, runs, t_end, h, held, x_box=None):
    """Runs of the real system behind the reduced model with random held inputs of size at most
    ``u_max``; returns the largest error (Euclidean), the largest one per state and the range
    of the real input. Runge-Kutta steps of length ``h``."""
    a = model.abstract
    r, q = a.B.shape
    worst, each, lo, hi = 0.0, 0.0, np.inf, -np.inf
    for _ in range(runs):
        z = np.zeros(r) if x_box is None else rng.uniform(-0.5, 0.5, r) * x_box
        x = model.predicted_state(z)
        for k in range(round(t_end / h)):
            if k % held == 0:
                v = rng.normal(size=q)
                v *= u_max * rng.choice([0.3, 1.0]) / np.linalg.norm(v)
                if x_box is not None and np.linalg.norm(z + held * h * (a.B @ v)) > x_box:
                    v = -np.sign(z @ a.B @ v) * v

            def rhs(s, v=v):
                u = model.interface.concrete_inputs(s[r:], s[:r], v)
                return np.concatenate([a.A @ s[:r] + a.B @ v, f(s[r:], u)])

            s = np.concatenate([z, x])
            k1 = rhs(s)
            k2 = rhs(s + h / 2 * k1)
            k3 = rhs(s + h / 2 * k2)
            k4 = rhs(s + h * k3)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            z, x = s[:r], s[r:]
            e = x - model.predicted_state(z)
            worst, each = max(worst, np.linalg.norm(e)), np.maximum(each, np.abs(e))
            u = model.interface.concrete_inputs(x, z, v)
            lo, hi = np.minimum(lo, u), np.maximum(hi, u)
        if x_box is not None:
            assert np.linalg.norm(z) <= model.x_hat_max
    return worst, each, lo, hi


def paper_a():
    print("A. Samari, Nejati, Lavaei 2025 (linear, exact data)")
    printed = {
        "motor": (5.1859e-4, 7.5529e-5, 0.7282),
        "spacecraft": (9.0420e-9, 2.1718e-9, 0.3603),
    }
    for name, A, B, P, Th, Ah, Bh, Xi, Psi, k_hat, u_max, T, rows in PAPER_A:
        Ah, Bh, Xi, Psi = (np.atleast_2d(np.asarray(a, float)) for a in (Ah, Bh, Xi, Psi))
        n, m = B.shape
        print(f" {name}: {n} states -> {len(Ah)}")
        res = np.abs(A @ Th - Th @ Ah + B @ Xi).max()
        w = np.linalg.eigvalsh(P)
        print(f"  printed matrices: A R - R A_hat + B Xi = 0 up to {res:.1g}")
        if name in printed:
            alpha, rho, shown = printed[name]
            u = 10.0 if name == "motor" else 6.0
            gain = rho / (alpha * (k_hat - 1.0))
            print(f"  smallest eigenvalue of the printed P {w[0]:.3g} (printed {alpha:.3g})")
            print(f"  printed bound {shown}: (rho / (alpha kappa)) |u_hat| = {gain * u:.4f}")
            print(f"  corrected bound sqrt(rho / (alpha kappa)) |u_hat| = {gain**0.5 * u_max:.2f}")
        else:
            print(f"  smallest eigenvalue of the printed P {w[0]:.2g}")
        rng = np.random.default_rng(1)
        T = max(T, n + m)
        X, U = rng.uniform(-1, 1, (T, n)), rng.uniform(-1, 1, (T, m))
        mod = certified_reduced_model(
            X, U, X @ A.T + U @ B.T, Ah, Bh,
            anchor=(np.eye(n)[rows], Th[rows]), x_hat_max=6.0, u_hat_max=u_max, rates=[k_hat / 2],
        )  # fmt: skip
        print(
            f"  ddma, {T} samples: R within {max(np.abs(mod.R - Th).max(), 1e-7):.1g} of the "
            "printed one"
        )
        print(
            f"  proven bound {mod.output_bound():.3g} for |u_hat| <= {u_max:.3g}"
            " with the same kappa_hat"
        )
        h = 0.05 / max(1.0, np.abs(np.linalg.eigvals(A + B @ mod.interface.K)).max())
        steps = int(min(4000, 6.0 / h))
        e = follow(
            lambda x, u, A=A, B=B: A @ x + B @ u, mod, u_max, rng, 3, steps * h, h, steps // 6
        )[0]
        assert e <= mod.output_bound() * (1 + 1e-6)
        print("  simulated runs stay within the bound")
        if name == "motor":
            mod = certified_reduced_model(
                X, U, X @ A.T + U @ B.T, Ah, Bh,
                anchor=(np.eye(n)[rows], Th[rows]), x_hat_max=6.0, u_hat_max=u_max,
            )  # fmt: skip
            print(f"  with a rate of ddma's choice: proven bound {mod.output_bound():.3f}")
            c = mod.coordinate_bounds()[:3]
            lo, hi = np.array([1, 1, 0.3]) + c, np.array([1.5, 1.5, 0.7]) - c
            R = mod.R[:3, 0]
            a, b = np.max(lo / R), np.min(hi / R)
            a, b = np.ceil(100 * a) / 100, np.floor(100 * b) / 100
            print(
                "  safe set [1, 1.5]^2 x [0.3, 0.7]: proven while the reduced state is in "
                f"[{a:.2f}, {b:.2f}]; with the printed bound, "
                "corrected or not, that range is empty"
            )
    # the printed bound against one scalar system
    c, k_hat, eps = 0.1, 2.0, 1.0
    gain = c**2 / eps / (k_hat - eps)
    print(" counterexample to the printed bound: x' = -x, x_hat' = -x_hat - 0.1 u_hat")
    print(
        f"  u_hat = 1: error {c * (1 - np.exp(-20.0)):.4f} at t = 20; printed bound {gain:.4f}, "
        f"corrected {gain**0.5:.4f}"
    )


# ------------------------------------------------------------------------------ paper B


def rk4(f, x, u, h, steps):
    for _ in range(steps):
        a = f(x, u)
        b = f(x + h / 2 * a, u)
        c = f(x + h / 2 * b, u)
        x = x + h / 6 * (a + 2 * b + 2 * c + f(x + h * c, u))
    return x


def chain(x, u):
    return -x + np.concatenate([u, 0.25 * np.tanh(35 * x[:-1])])


def chain_basis(x):
    return np.tanh(35 * x[:, :-1])


def academic(x, u):
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12 = x
    n = 0.7 * np.log(1 + np.tanh(x1) ** 4) / (1 + x5**2)
    return np.array(
        [
            -2 * x1 - x2 - 0.25 * np.log(1 + x10**2) + n + u[0],
            2 * x1 - 3 * x2 - 2 * x3,
            x2 - 4 * x3 - 2 * x4 + 0.2 * np.arctan(np.sin(x8 * x10) ** 2),
            2 * x5 - 5 * x4 - x3 + u[1],
            -6 * x5 - x6,
            2 * x7 - 7 * x6 - 2 * x5,
            x6 - 8 * x7 - 2 * x8,
            -x7 - 9 * x8 - 0.5 * np.sin(x1) ** 2 / (1 + x3**2) + u[2],
            -2 * x8 - 10 * x9 - 2 * x10,
            x9 - 11 * x10 + 0.25 * np.log(1 + x10**2) + u[3],
            x10 - 12 * x11,
            x11 - 13 * x12,
        ]
    )


def academic_basis(x):
    return np.column_stack(
        [
            np.log(1 + x[:, 9] ** 2),
            np.log(1 + np.tanh(x[:, 0]) ** 4) / (1 + x[:, 4] ** 2),
            np.arctan(np.sin(x[:, 7] * x[:, 9]) ** 2),
            np.sin(x[:, 0]) ** 2 / (1 + x[:, 2] ** 2),
        ]
    )


def record(f, x, draw, T, tau, noise, rng):
    X, U, D = [], [], []
    for _ in range(T):
        u = draw()
        X.append(x)
        U.append(u)
        D.append(f(x, u) + rng.uniform(-noise, noise, len(x)))
        x = rk4(f, x, u, tau / 10, 10)
    return np.array(X), np.array(U), np.array(D)


def printed_b(lam, mu, q1, xq1, q2, q3, res, n2, xh2, uh2, alpha, kappa):
    rho = res**2 / mu[3] + lam * q3**2 / mu[4]
    eta = (xq1**2 / mu[0] + lam * q1**2 / mu[1]) * n2 + lam * q2**2 / mu[2] * xh2
    return rho, eta, np.sqrt((rho * uh2 + eta) / (alpha * kappa))


def paper_b():
    print("B. Samari, Sandberg, Johansson, Lavaei 2026 (nonlinear, noisy derivatives)")
    print(" inverter chain: 20 states -> 1")
    rho, eta, b = printed_b(
        0.0140, [1, 0.1, 0.1, 0.1, 0.1], 0.3210, 0.25, 0.3301, 0.0390,
        7.2716e-4, 19, 4, 1, 0.3457, 0.7,
    )  # fmt: skip
    print(f"  printed norms in the formulas: rho {rho:.4e}, eta {eta:.4f}, bound {b:.4f}")
    print("  printed:                       rho 2.1807e-04, eta 1.5226, bound 2.5084")
    rng = np.random.default_rng(0)
    data = record(
        chain, rng.uniform(-1, 1, 20), lambda: rng.choice([-1.0, 1.0], 1), 700, 0.2, 1e-3, rng
    )
    common = dict(
        anchor=(np.eye(20)[:1], [[1.0]]), x_hat_max=2.0, u_hat_max=1.0, noise=20**0.5 * 1e-3,
        basis=chain_basis, basis_max=19**0.5, rates=[0.7],
    )  # fmt: skip
    for label, cap, out in (("all states", 2.0, None), ("x1 only", 2.0, np.eye(20)[:1])):
        mod = certified_reduced_model(
            *data, [[-0.01]], [[1.0]], **common, feedback_max=cap, outputs=out
        )
        c = mod.coordinate_bounds()
        print(
            f"  ddma, bound for {label} minimised: {mod.output_bound():.3f} for the state, "
            f"{c[0]:.3f} for x1; Xi {mod.interface.Xi[0, 0]:.2f}, Psi {mod.interface.Psi[0, 0]:.4f}"
        )
    a, b = np.ceil(100 * (c[0] - 1)) / 100, np.floor(100 * (2 - c[0])) / 100
    print(
        f"  safety -1 <= x1 <= 2: proven if the reduced state is kept in [{a:.2f}, {b:.2f}]; with "
        "the printed bound that range is empty"
    )
    e, each, lo, hi = follow(chain, mod, 1.0, rng, 3, 20.0, 0.02, 25, x_box=1.5)
    B = mod.input_box(Box([-2], [2]), Box([-1], [1]))
    print(
        f"  simulated: error {e:.2f}, input in [{lo[0]:.2f}, {hi[0]:.2f}] "
        f"(proven [{B.lo[0]:.2f}, {B.hi[0]:.2f}])"
    )
    assert e <= mod.output_bound() and np.all(each <= c)
    print(" academic system: 12 states -> 2")
    rho, eta, b = printed_b(
        0.0024, [2] * 5, 2.7623, 0.1815, 1.9837, 0.0119, 0.2010, 16, 72, 72, 0.3602, 2.3
    )
    print(f"  printed norms in the formulas: rho {rho:.4f}, eta {eta:.4f}, bound {b:.4f}")
    print("  printed:                       rho 0.0202, eta 0.7502, bound 1.6314")
    for amp in (10.0, 60.0):
        rng = np.random.default_rng(0)
        data = record(
            academic, np.ones(12), lambda a=amp, g=rng: g.uniform(-a, a, 4), 50, 0.1, 2e-3, rng
        )
        mod = certified_reduced_model(
            *data, -1e-4 * np.eye(2), 0.1 * np.eye(2),
            anchor=(np.eye(12)[:2], np.eye(2)), x_hat_max=72**0.5, u_hat_max=72**0.5,
            noise=12**0.5 * 2e-3, basis=academic_basis, basis_max=4.0,
            rates=[2.3], feedback_max=20.0,
        )  # fmt: skip
        box = mod.state_box(Box([-6, -6], [6, 6]))
        AK = mod.systems.center[:, 4:16] + mod.systems.center[:, :4] @ mod.interface.K
        steps = int(np.ceil(np.abs(np.linalg.eigvals(AK)).max() / 1.5 / 10)) * 10  # per time unit
        t_end = min(20.0, 40000 / steps)
        e = follow(academic, mod, 6.0, rng, 3, t_end, 1 / steps, steps, x_box=6.0)[0]
        print(
            f"  ddma, recorded with inputs up to {amp:.0f}: |Q1| {mod.info['norms']['Q1']:.2f}, "
            f"bound {mod.output_bound():.2f}, simulated error {e:.2f}, "
            f"proven |x10| <= {max(-box.lo[9], box.hi[9]):.2f} (|N| <= 4 needs 6.37)"
        )
        assert e <= mod.output_bound()


# ------------------------------------------------------------------------------ paper C


def paper_c():
    from ddma.benchmarks.six_state_samari import A, B, E

    print("C. Samari, Sandberg, Johansson, Lavaei 2026 (discrete time, disturbance)")
    print(" six states -> 2")
    mu = [0.1540, 0.0480, 0.0479, 0.3118, 0.3111, 0.9977]
    lam, eps = 4.5e-5, 1.5e-3
    rho = (1 + 1 / mu[1] + 1 / mu[3] + mu[5]) * (1.6701e-4 + lam**0.5 * 6.127e-6) ** 2
    psi = (1 + 1 / mu[0] + mu[3] + mu[4]) * lam * 0.0847**2 * 72
    psi += (1 + 1 / mu[2] + 1 / mu[4] + 1 / mu[5]) * eps**2
    b = np.sqrt((rho * 72 + psi) / (0.8284 * 0.19))
    print(f"  printed norms in the formulas: rho {rho:.4e}, psi {psi:.4e}, bound {b:.4f}")
    print("  printed:                       rho 7.2623e-07, psi 2.4735e-04, bound 0.0436")
    R = np.array(
        [[0.5, 0, -0.375, -1.1626, -1.5361, -0.5551], [0, 0.5, 1.125, 2.9377, 3.9219, 1.5899]]
    ).T
    got = {}
    for seed in range(8):
        rng = np.random.default_rng(seed)
        x, X, U, Y = np.zeros(6), [], [], []
        for _ in range(20):
            u = rng.normal(-15, 30, 2)
            y = A @ x + B @ u + E[:, 0] * rng.uniform(-1e-3, 1e-3)
            X.append(x)
            U.append(u)
            Y.append(y)
            x = y
        for key, noise in (("bound", eps), ("direction", 1e-6 * E @ E.T)):
            mod = certified_reduced_model(
                X, U, Y, (1 - 1e-6) * np.eye(2), 1e-4 * np.eye(2),
                anchor=(np.eye(6)[:2], 0.5 * np.eye(2)), x_hat_max=72**0.5, u_hat_max=72**0.5,
                time="discrete", noise=noise, rates=[0.81],
            )  # fmt: skip
            got.setdefault(key, []).append(
                (mod.output_bound(), mod.info["norms"]["Q2"], np.abs(mod.R - R).max())
            )
            worst = 0.0
            for _ in range(5):
                z = rng.uniform(-3, 3, 2)
                x = mod.predicted_state(z)
                for _ in range(200):
                    v = rng.uniform(-6, 6, 2)
                    u = mod.interface.concrete_inputs(x, z, v)
                    x = A @ x + B @ u + E[:, 0] * rng.choice([-1e-3, 1e-3])
                    z = mod.abstract.A @ z + mod.abstract.B @ v
                    worst = max(worst, np.linalg.norm(x - mod.predicted_state(z)))
            assert worst <= mod.output_bound()
            got.setdefault(key + " sim", []).append(worst)
    for key, text in (("bound", "|w| <= 0.0015"), ("direction", "direction of w known")):
        g = np.array(got[key])
        print(
            f"  ddma, 8 data sets, {text}: bound {g[:, 0].min():.3f} to {g[:, 0].max():.3f} "
            f"(|K1| {g[:, 1].min():.2f} to {g[:, 1].max():.2f}, printed 0.0847), "
            f"R within {g[:, 2].max():.2f} of the printed one, simulated error "
            f"{max(got[key + ' sim']):.4f}"
        )


if __name__ == "__main__":
    parts = sys.argv[1:] or ["A", "B", "C"]
    for key, run in (("A", paper_a), ("B", paper_b), ("C", paper_c)):
        if key in parts:
            run()
