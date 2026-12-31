"""Balanced truncation from noisy data, recomputed with ``ddma.methods.data_balanced_truncation``:

A. M. Burohman, B. Besselink, J. M. A. Scherpen, M. K. Camlibel, "From Data to Reduced-Order Models
via Generalized Balanced Truncation", IEEE TAC 68(10), 2023 (read as arXiv:2109.11685v2).

Section V: a cart with a double pendulum, six states reduced to three, five noise levels. Printed
numbers: those of the text and of Figures 1 and 4 (the values behind the figures are in the TeX
files that the authors put on arXiv). The authors' recordings are not published, so ddma makes its
own, eight for each noise level. Two things had to be found out first:

1. the noise model as printed (Phi11 = 1.35 sigma^2 I for all 200 samples together) admits no system
   at all. 1.35 sigma^2 per sample, 270 sigma^2 in total, fits the noise;
2. the noise-free output of Figure 3 belongs to the input u(k) = 2 sin(k/2) + cos(k/4), the printed
   formula (22) read in seconds (0.5 s per step), not in steps.

The last part shows that the "only if" of Theorem 3 and Proposition 3 is false.

Run: ``python reproductions/tac2023_burohman.py``.
"""

from __future__ import annotations

import numpy as np

from ddma.core import Box
from ddma.core.system.statespace import LinearSystem
from ddma.methods.data_balanced_truncation import (
    consistent_linear_systems,
    data_balanced_truncation,
)
from ddma.methods.reduction import balanced_truncation, hankel_singular_values
from ddma.numerics.certificates import CertificateError

A = np.array(
    [
        [0.9299, 0.4160, 0.7447, 0.2291, 0.2452, 0.0592],
        [-0.1869, 0.7430, 0.3318, 0.7617, 1.0859, 0.3560],
        [0.0380, 0.0477, -0.3644, 0.0647, 0.1370, 0.0766],
        [0.0169, 0.0549, -0.0972, -0.3693, -0.8685, 0.0484],
        [0.0250, 0.0285, 0.2741, 0.1393, -0.0474, 0.1615],
        [0.1108, 0.1358, -1.7370, 0.1855, -1.8002, -0.2311],
    ]
)
B = np.array([[0.0701, 0.1869, -0.0380, -0.0169, -0.0250, -0.1108]]).T
C, D = np.eye(6)[:1], np.zeros((1, 1))
TRUE = np.block([[A, B], [C, D]])
SAMPLES, ORDER = 200, 3

LEVELS = (0.002, 0.005, 0.01, 0.03, 0.05)
#: Figure 1: Hankel singular values of the true system and the generalised ones at each level
PRINTED_TRUE = (1.18744, 0.70046, 0.04284, 0.02058, 0.00411, 0.00004)
PRINTED_HSV = {
    0.002: (1.50889, 1.08157, 0.09967, 0.03963, 0.03224, 0.01251),
    0.005: (1.57448, 1.10379, 0.20348, 0.07245, 0.07109, 0.03671),
    0.01: (1.62593, 1.17854, 0.54363, 0.24672, 0.18918, 0.13948),
    0.03: (1.93367, 1.48295, 1.28578, 0.96090, 0.88386, 0.65766),
    0.05: (3.14004, 2.91446, 2.71294, 2.50707, 1.47366, 1.42257),
}
#: Figure 4: a priori bound, a posteriori bound, error; ordinary balanced truncation: 0.0314
PRINTED_ERR = {
    0.002: (0.31761, 0.16151, 0.0405),
    0.005: (0.75431, 0.37251, 0.0470),
    0.01: (1.13351, 0.56321, 0.0507),
    0.03: (2.43501, 1.29501, 0.0513),
    0.05: (4.47481, 4.02141, 1.2331),
}
#: Figure 3, noise-free output of the true system, first 40 values (four digits)
FIGURE_3 = np.array(
    [
        0.2317, -0.2219, -0.3148, 0.4271, 0.8357, 1.1322, 1.6292, 2.0379, 2.1158, 1.9380,
        1.5385, 0.8881, 0.0727, -0.7547, -1.4773, -2.0059, -2.2692, -2.2476, -1.9827, -1.5527,
        -1.0513, -0.5716, -0.1841, 0.0803, 0.2321, 0.3153, 0.3917, 0.5207, 0.7397, 1.0499,
        1.4130, 1.7580, 1.9976, 2.0492, 1.8574, 1.4100, 0.7444, -0.0565, -0.8796, -1.6042,
    ]
)  # fmt: skip


def input_signal(k, step=0.5):
    """Formula (22) at the time ``step * k``; ``step = 1`` is the formula as printed."""
    return 2.0 * np.sin(step * k) + np.cos(0.5 * step * k)


def record(level, seed, step=0.5):
    """One recording: states, inputs, successors, outputs (one row per sample)."""
    rng = np.random.default_rng(seed)
    x, rows = rng.normal(size=6), []
    for k in range(SAMPLES):
        u = np.array([input_signal(k, step)])
        y = C @ x + level * rng.normal(size=1)
        nxt = A @ x + B @ u + level * rng.normal(size=6)
        rows.append((x, u, nxt, y))
        x = nxt
    return tuple(np.array(a) for a in zip(*rows))


def distance(S, R, n: int, points: int = 2000) -> float:
    """H-infinity distance of two single-input single-output systems on a grid of frequencies."""
    z = np.exp(1j * np.linspace(0, np.pi, points))

    def response(M, k):
        a, b, c, d = M[:k, :k], M[:k, k:], M[k:, :k], M[k:, k:]
        rhs = np.broadcast_to(b, (points, k, 1))
        return (c @ np.linalg.solve(z[:, None, None] * np.eye(k) - a, rhs))[:, 0, 0] + d[0, 0]

    return float(np.abs(response(S, n) - response(R, R.shape[0] - 1)).max())


def misfit_of_figure_3(step) -> float:
    """Root mean square misfit of Figure 3 for the best initial state."""
    x, forced, free, M = np.zeros(6), [], [], np.eye(6)
    for k in range(len(FIGURE_3)):
        forced.append(x[0])
        free.append(M[0])
        x, M = A @ x + B[:, 0] * input_signal(k, step), A @ M
    rest = FIGURE_3 - np.array(forced)
    x0 = np.linalg.lstsq(np.array(free), rest, rcond=None)[0]
    return float(np.sqrt(np.mean((rest - np.array(free) @ x0) ** 2)))


def counterexample():
    """A set of systems in which only one entry really varies, and its reduced model: returns
    ``(gamma of Proposition 3, gamma of Theorem 3, largest true distances for both)``."""
    S = np.array([[-0.3, -0.3, 1.5], [1.1, 0.8, -0.8], [0.1, 0.1, 0.0]])
    half, thin = 0.8, 1e-6
    # three samples with [X; U] = H, no misfit, and noise energy Phi: exactly the set
    # {S + Phi^(1/2) Delta (H H^T)^(-1/2)}, in which only the first entry moves by up to 0.8
    H = np.diag([1.0, 1e3, 1e3])
    Z = S @ H
    data = consistent_linear_systems(
        H[:2].T, H[2:].T, Z[:2].T, Z[2:].T, noise_energy=np.diag([half**2, thin, thin])
    )
    model = data_balanced_truncation(data, 1)
    red = model.reduced_set
    grid = np.linspace(-1, 1, 41)
    corner = np.diag([1.0, 0, 0])
    full = [S + t * half * corner for t in grid]
    width = np.sqrt(red.G[0, 0] * red.F[0, 0])
    small = [red.center + t * width * corner[:2, :2] for t in grid[::4]]
    one = max(distance(M, red.center, 2, 500) for M in full)
    both = max(distance(M, R, 2, 500) for M in full for R in small)
    return model.error_bound(), model.uniform_error_bound(), one, both


def main():
    free = [Box(np.full(k, -np.inf), np.full(k, np.inf)) for k in (6, 1)]
    system = LinearSystem(A=A, B=B, C=C, D=D, state_space=free[0], input_space=free[1])
    print("Hankel singular values of the true system:", hankel_singular_values(system).round(4))
    print("  printed (Figure 1):                     ", np.round(PRINTED_TRUE, 4))
    bt = balanced_truncation(system, ORDER).reduced
    err = distance(TRUE, np.block([[bt.A, bt.B], [bt.C, bt.D]]), 6)
    print(f"ordinary balanced truncation to 3 states: error {err:.4f} (printed 0.0314)")
    print("\nFigure 3, noise-free output: root mean square misfit for the best initial state")
    print(f"  input (22) as printed {misfit_of_figure_3(1.0):.3f}, ", end="")
    print(f"read in seconds (two steps per second): {misfit_of_figure_3(0.5):.4f}")
    X, U, Xn, Y = record(0.01, 0)
    try:
        consistent_linear_systems(X, U, Xn, Y, noise_energy=1.35 * 0.01**2)
    except ValueError as exc:
        print(f"noise model as printed: {exc}")

    print("\nEight recordings for each noise level: median [smallest, largest]")
    for level in LEVELS:
        got, fits = [], 0
        for seed in range(8):
            X, U, Xn, Y = record(level, seed)
            data = consistent_linear_systems(
                X, U, Xn, Y, noise_energy=1.35 * SAMPLES * level**2
            )  # fmt: skip
            fits += data.contains(TRUE)
            try:
                mod = data_balanced_truncation(data, ORDER)
            except CertificateError:
                continue
            err = distance(TRUE, mod.reduced_set.center, 6)
            g0, g = mod.error_bound(), mod.uniform_error_bound()
            assert g0 <= g * (1 + 1e-6) and (err < g0 or not data.contains(TRUE))
            got.append((g, g0, err, *mod.hsv))
        got = np.array(got)
        print(f"noise {level}: common Gramians in {len(got)} of 8, true system in the set {fits}")
        names = ("a priori bound", "a posteriori bound", "error")
        for i, name in enumerate(names):
            v = got[:, i]
            print(
                f"  {name:19s} {np.median(v):.2f} [{v.min():.2f}, {v.max():.2f}]"
                f"   printed {PRINTED_ERR[level][i]:.2f}"
            )
        print("  generalised singular values", np.median(got[:, 3:], axis=0).round(2))
        print("  printed                    ", np.round(PRINTED_HSV[level], 2))

    g0, g, one, both = counterexample()
    print("\nThe bounds are not the smallest ones (one entry of A uncertain, two states to one):")
    print(f"  Proposition 3 gives {g0:.2f}, the largest distance is {one:.3f}")
    print(f"  Theorem 3 gives {g:.2f}, the largest distance is {both:.3f}")


if __name__ == "__main__":
    main()
