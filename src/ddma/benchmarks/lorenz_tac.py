"""A6 ``lorenz_tac``: controlled Lorenz system with bounded derivatives (TAC 2024).

Source: Makdesi, Girard, Fribourg, IEEE TAC 2024 [makdesi2024datadriven], Section V-C,
eq. (40), with the first line read as in the original Lorenz system [lorenz1963deterministic]:

.. math::

    x(k+1) &= x(k) + (\\sigma (y(k) - x(k)) + w_1(k)) T_0, \\\\
    y(k+1) &= y(k) + (\\rho x(k) - x(k) z(k) - y(k) + u(k) + w_2(k)) T_0, \\\\
    z(k+1) &= z(k) + (x(k) y(k) - \\beta z(k) + w_3(k)) T_0,

:math:`\\sigma = 10`, :math:`\\beta = 8/3`, :math:`\\rho = 28`, :math:`T_0 = 0.01` s,
:math:`|w_i| \\le 0.5`, :math:`X = [-10, 10]^3`, :math:`U = [-200, 200]`. Specification: the
maximal controlled invariant set in :math:`X_s = X`. Reproduction: ``reproductions/tac_lorenz.py``.
"""

import numpy as np

from ..core.system.statespace import DiscreteTimeSystem
from ..core.system.timedomain import DiscreteTime, SampledFrom
from ._record import Benchmark, Box, Source, Specification

#: the step is one explicit Euler step taken as the system (no claim about the
#: continuous-time model, :class:`~ddma.core.SampledFrom`)
EULER_STEP = SampledFrom("approximation", "one explicit Euler step")

SIGMA, BETA, RHO, T0, W_BOUND = 10.0, 8.0 / 3.0, 28.0, 0.01, 0.5
X_LO, X_HI = -10.0 * np.ones(3), 10.0 * np.ones(3)
U_LO, U_HI = np.array([-200.0]), np.array([200.0])

# Jacobian bounds printed in Section V-C, rounded to three significant digits by the paper:
# true values (J) and values estimated from data (J_D); J^x is 3 x 3, J^u is 3 x 1.
REPORTED_BOUNDS = {
    "Jx_hi_true": [[0.9, 0.1, 0.0], [0.38, 0.99, 0.1], [0.1, 0.1, 0.973]],
    "Jx_lo_true": [[0.9, 0.1, 0.0], [0.18, 0.99, -0.1], [-0.1, -0.1, 0.973]],
    "Ju_true": [0.0, 0.01, 0.0],
    "wT0_true": [0.005, 0.005, 0.005],
    "Jx_hi_data": [[0.9, 0.1, 1.64e-6], [0.377, 0.99, 9.46e-2], [9.09e-2, 9.31e-2, 0.975]],
    "Jx_lo_data": [[0.9, 0.1, -2.1e-7], [0.185, 0.989, -9.27e-2], [-9.3e-2, -9.2e-2, 0.97]],
    "Ju_hi_data": [-1.9e-7, 9.95e-3, 2.88e-6],
    "Ju_lo_data": [-1.9e-7, 9.95e-3, 4.58e-5],
    "wT0_data": [0.005, 5.85e-2, 5.76e-2],
}


def dynamics(x, u, w):
    """Successor of eq. (40), read with sigma (y - x), for batches of shape (K, .)."""
    a, b, c = x.T
    return (
        np.stack(
            [
                a + SIGMA * (b - a) * T0,
                b + (RHO * a - a * c - b + u[:, 0]) * T0,
                c + (a * b - BETA * c) * T0,
            ],
            axis=1,
        )
        + w * T0
    )


def benchmark() -> Benchmark:
    """The TAC 2024 controlled Lorenz benchmark."""
    X = Box(X_LO, X_HI)
    U = Box(U_LO, U_HI)
    return Benchmark(
        id="lorenz_tac",
        catalogue_id="A6",
        title="Controlled Lorenz system",
        system=DiscreteTimeSystem(
            dynamics,
            X,
            U,
            disturbance=Box(-W_BOUND * np.ones(3), W_BOUND * np.ones(3)),
            time=DiscreteTime(period=T0, sampled_from=EULER_STEP),
            state_names=("x", "y", "z"),
            input_names=("u",),
            disturbance_names=("w1", "w2", "w3"),
        ),
        sets={"X": X, "U": U, "X_data": X, "U_data": U},
        spec=Specification(
            "safety", {"safe": X}, description="maximal controlled invariant set in X_s = X"
        ),
        tags={"bounded_derivatives", "polynomial", "nonlinear", "bounded_noise", "euler"},
        source=Source(
            "makdesi2024datadriven",
            "Section V-C, eq. (40)",
            "also thesis Section 4.5.3 [makdesi2023thesis]; system from [lorenz1963deterministic]",
        ),
        setup={
            "data_law": "uniform",
            "n_data_bounds_step1": 5 * 10**4,
            "n_data_bounds_step2": 10**6,
            "n_data_abstraction": 10**8,
            "K": 100,
            "c": 0.05,
            "parameters": {"sigma": SIGMA, "beta": BETA, "rho": RHO, "T0": T0},
        },
        reported={
            **REPORTED_BOUNDS,
            "time_bounds_step1_s": 12.4,
            "time_bounds_step2_s": 0.5,
            "time_abstraction_s": 929.2,
            "beta": 1e-6,
            "violation_probability_below": 2e-5,
        },
        status="verified",
        notes=(
            "Erratum: eq. (40) prints the first line as sigma (x - y + w1) T0. The Jacobian "
            "printed in the same section (0.9 and +0.1 in the first row) and the true "
            "w T0 = 0.005 fit x + (sigma (y - x) + w1) T0, the standard Lorenz form used here "
            "and in reproductions/tac_lorenz.py.",
            "The paper prints the lower data bound of J^u_3 (4.58e-5) above the upper one "
            "(2.88e-6); copied as printed.",
        ),
    )
