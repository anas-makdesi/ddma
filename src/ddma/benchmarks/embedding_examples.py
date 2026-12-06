"""A8 ``lotka_volterra_2d`` and A9 ``nonlinear_chain_10d`` (monotone embeddings paper).

Source: [makdesi2026embeddings], Section 7.

A8, Section 7.1: competitive Lotka-Volterra system

.. math::

    x_1(t+1) &= x_1(t)\\,(1 + r_1 (1 - a_{11} x_1(t) - a_{12} x_2(t))) + u_1(t), \\\\
    x_2(t+1) &= x_2(t)\\,(1 + r_2 (1 - a_{22} x_2(t) - a_{21} x_1(t))) + u_2(t),

:math:`r_1 = r_2 = 1`, :math:`a_{11} = a_{22} = 1.2`, :math:`a_{12} = a_{21} = 0.2`,
:math:`x \\in [0.5, 1.5]^2`, :math:`u \\in [-0.1, 0.1]^2`. The printed equation omits
:math:`a_{11}, a_{22}`; see the entry's notes.

A9, Section 7.2: ring of :math:`N = 10` coupled units, indices modulo :math:`N`,

.. math::

    x_i(t+1) = 0.5 x_i(t) + 0.1 \\sin(x_{i-1}(t)) + 0.1 \\cos(x_{i+1}(t)) + u_i(t),

on :math:`x \\in [-2, 2]^{10}`. The input set is not stated.

Both ask for a controlled invariant set in the state set. No reproduction script yet.
"""

import numpy as np

from ._record import Benchmark, Box, Noise, Source, Specification, System

R1 = R2 = 1.0
A11 = A22 = 1.2
A12 = A21 = 0.2
N_CHAIN = 10


def lotka_volterra(x, u, w):
    """Successor of the Lotka-Volterra system with the self-competition terms a11, a22."""
    x1, x2 = x.T
    return np.stack(
        [
            x1 * (1 + R1 * (1 - A11 * x1 - A12 * x2)) + u[:, 0],
            x2 * (1 + R2 * (1 - A22 * x2 - A21 * x1)) + u[:, 1],
        ],
        axis=1,
    )


def chain(x, u, w):
    """Successor of the ring of Section 7.2 for batches ``x``, ``u`` of shape (K, 10)."""
    return 0.5 * x + 0.1 * np.sin(np.roll(x, 1, axis=1)) + 0.1 * np.cos(np.roll(x, -1, axis=1)) + u


def benchmark_lotka_volterra() -> Benchmark:
    """A8: the competitive Lotka-Volterra example, Section 7.1."""
    X = Box([0.5, 0.5], [1.5, 1.5])
    U = Box([-0.1, -0.1], [0.1, 0.1])
    return Benchmark(
        id="lotka_volterra_2d",
        catalogue_id="A8",
        title="Competitive Lotka-Volterra system with control",
        system=System(
            lotka_volterra,
            "discrete",
            n_x=2,
            n_u=2,
            n_w=0,
            state_names=("x1", "x2"),
            input_names=("u1", "u2"),
        ),
        sets={"X": X, "U": U, "X_data": X, "U_data": U},
        noise=Noise(),
        spec=Specification("safety", {"safe": X}, description="controlled invariant set in X"),
        tags={"bounded_derivatives", "nonlinear", "polynomial"},
        source=Source("makdesi2026embeddings", "Section 7.1, unnumbered equation"),
        setup={
            "n_data": 200,
            "derivative_bounds": {
                "dfi_dxi": [-1.9, 0.7],
                "dfi_dxj": [-0.3, -0.1],
                "dfi_dui": 1.0,
            },
            "parameters": {"r1": R1, "r2": R2, "a11": A11, "a22": A22, "a12": A12, "a21": A21},
        },
        reported={"invariant_pairs": 279, "time_s": 2.5},
        status="partial",
        notes=(
            "The printed equation reads x_i (1 + r_i (1 - x_i - a_ij x_j)) and does not use "
            "a11 = a22 = 1.2, which the paper lists. The printed derivative bound "
            "df_i/dx_i in [-1.9, 0.7] holds for x_i (1 + r_i (1 - a_ii x_i - a_ij x_j)) on X "
            "(2 - 2.4 x_i - 0.2 x_j), not for the printed equation ([-1.3, 0.9]); the entry "
            "uses a_ii. To confirm with the author.",
        ),
    )


def benchmark_chain() -> Benchmark:
    """A9: the ten-unit nonlinear ring, Section 7.2."""
    inf = np.inf
    X = Box(-2.0 * np.ones(N_CHAIN), 2.0 * np.ones(N_CHAIN))
    return Benchmark(
        id="nonlinear_chain_10d",
        catalogue_id="A9",
        title="Ring of ten coupled nonlinear units",
        system=System(
            chain,
            "discrete",
            n_x=N_CHAIN,
            n_u=N_CHAIN,
            n_w=0,
            state_names=tuple(f"x{i}" for i in range(1, N_CHAIN + 1)),
            input_names=tuple(f"u{i}" for i in range(1, N_CHAIN + 1)),
        ),
        sets={"X": X, "U": Box(-inf * np.ones(N_CHAIN), inf * np.ones(N_CHAIN)), "X_data": X},
        noise=Noise(),
        spec=Specification("safety", {"safe": X}, description="controlled invariant set in X"),
        tags={"bounded_derivatives", "nonlinear", "scalable"},
        source=Source("makdesi2026embeddings", "Section 7.2, unnumbered equation"),
        setup={
            "n_data": 1000,
            "N": N_CHAIN,
            "derivative_bounds": {
                "dfi_dxi": 0.5,
                "dfi_dxim1": [-0.1, 0.1],
                "dfi_dxip1": [-0.1, 0.1],
                "dfi_dui": 1.0,
            },
        },
        reported={"time_s_below": 60.0},
        status="partial",
        notes=(
            "The input set is not stated in the paper; U is unbounded here, so the entry "
            "cannot draw data or inputs until the input set is known.",
        ),
    )
