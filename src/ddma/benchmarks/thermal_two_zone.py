"""A10 ``thermal_two_zone``: linear two-zone thermal cell with a heat-recovery unit.

Source: [makdesi_hierarchical], Section II, eq. (1), and Section VI, eq. (25). The concrete
system (1) is :math:`x_{k+1} = A x_k + B u_k + D w_k`, :math:`y_k = C x_k`, with

.. math::

    A = \\begin{bmatrix} 0.85 & -0.25 \\\\ 0.05 & 0.60 \\end{bmatrix}, \\quad
    B = \\begin{bmatrix} 0.15 & 0 \\\\ 0 & 0.10 \\end{bmatrix}, \\quad D = 0.1 I, \\quad C = I,

in deviation coordinates about 20 °C. The plant is not monotone (:math:`A_{12} < 0`).
:math:`U = [-1, 1]^2`, :math:`w \\in [-0.4, 0.4]^2`, safe set (comfort band)
:math:`C = [-1, 1]^2`. The disturbance matrix is :math:`D` in the manuscript and :math:`E` in
ddma's notation table. No reproduction script yet.
"""

import numpy as np

from ..core.statespace import LinearSystem
from ._record import Benchmark, Box, Source, Specification

A = np.array([[0.85, -0.25], [0.05, 0.60]])
B = np.diag([0.15, 0.10])
E = 0.1 * np.eye(2)  # D in the manuscript


def dynamics(x, u, w):
    """Successor :math:`A x + B u + E w` for batches of shape (K, 2) (the entry's system is
    the :class:`~ddma.core.LinearSystem` with these matrices, whose ``step`` gives the same
    values)."""
    return x @ A.T + u @ B.T + w @ E.T


def benchmark() -> Benchmark:
    """The two-zone thermal cell of the hierarchical-control manuscript."""
    C = Box([-1.0, -1.0], [1.0, 1.0])
    U = Box([-1.0, -1.0], [1.0, 1.0])
    return Benchmark(
        id="thermal_two_zone",
        catalogue_id="A10",
        title="Linear two-zone thermal cell (not monotone)",
        system=LinearSystem(
            A,
            B,
            state_space=C,
            input_space=U,
            E=E,
            disturbance=Box([-0.4, -0.4], [0.4, 0.4]),
            state_names=("T1", "T2"),
            input_names=("u1", "u2"),
            disturbance_names=("w1", "w2"),
        ),
        sets={"X": C, "U": U},
        spec=Specification(
            "safety", {"safe": C}, description="comfort band C = [-1, 1]^2 (output y = x)"
        ),
        tags={"linear", "bounded_noise"},
        source=Source("makdesi_hierarchical", "Section II, eq. (1); Section VI, eq. (25)"),
        setup={
            "interface_gain_K": [[-3.0, 0.0], [0.0, -2.0]],
            "Q_lyap": "10 I",
            "C_output": "I",
            "controller": "hierarchical, monotone embedding, learned monotone barrier (2 x 60)",
        },
        reported={
            "alpha": 0.332,
            "gamma_bar_w": 0.662,
            "delta": [0.184, 0.175],
            "C_gamma": [[-0.816, 0.816], [-0.825, 0.825]],
            "eta": [0.551, 0.351],
            "U_eta": [[-0.449, 0.449], [-0.649, 0.649]],
            "area_S0": 2.560,
            "area_C_gamma": 2.692,
        },
        status="verified",
        notes=(
            "The reported values are printed with the sign 'approximately' (3 digits).",
            "The manuscript has no venue yet.",
            "The manuscript states no state set; X is the comfort band C.",
            "S0 (Sec. VI-A) is not a given initial set: it is the set the learned barrier "
            "certifies (a result, area in reported), so the entry's X0 is X.",
        ),
    )
