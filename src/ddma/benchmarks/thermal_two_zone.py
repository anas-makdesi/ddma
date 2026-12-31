"""A10 ``thermal_two_zone``: linear two-zone thermal cell with a heat-recovery unit.

Source: [makdesi_hierarchical], Section II, eq. (1), and Section VI, eq. (25). The concrete
system (1) is :math:`x_{k+1} = A x_k + B u_k + D w_k`, :math:`y_k = C x_k`, with

.. math::

    A = \\begin{bmatrix} 0.85 & -0.25 \\\\ 0.05 & 0.60 \\end{bmatrix}, \\quad
    B = \\begin{bmatrix} 0.15 & 0 \\\\ 0 & 0.10 \\end{bmatrix}, \\quad D = 0.1 I, \\quad C = I,

in deviation coordinates about 20 °C. The plant is not monotone (:math:`A_{12} < 0`).
:math:`U = [-1, 1]^2`, :math:`w \\in [-0.4, 0.4]^2`, safe set (comfort band)
:math:`C = [-1, 1]^2`. The disturbance matrix is :math:`D` in the manuscript and :math:`E` in
ddma's notation table. Reproduction: ``reproductions/cdc2026_makdesi.py``.
"""

import numpy as np

from ..core.system.statespace import LinearSystem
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
            "The paper is accepted at IEEE CDC 2026.",
            "The manuscript states no state set; X is the comfort band C.",
            "S0 (Sec. VI-A) is not a given initial set: it is the set the learned barrier "
            "certifies (a result, area in reported), so the entry's X0 is X.",
        ),
    )


#: reading error of :func:`benchmark_read` (every temperature; ddma's choice, batch H2 of the
#: comparison, 2026-12-18)
READ_ERROR = 0.1
#: horizon of :func:`benchmark_read` in steps (ddma's choice)
READ_STEPS = 20


def benchmark_read() -> Benchmark:
    """The two-zone thermal cell as a finite-horizon output-safety control problem whose
    controller reads both temperatures with an error of at most :data:`READ_ERROR`
    (``sets["V"]``): keep :math:`y = x` in the comfort band :math:`[-1, 1]^2` for
    :data:`READ_STEPS` steps against every disturbance, from as many states of the band as
    possible. The shared low-dimensional entry of controllers that read the state with an error
    (batch H2 of the comparison); the error, the horizon and :math:`X_0 = C` are ddma's
    choices, not the manuscript's."""
    from .building_control import OUTPUT_SAFETY_CONTROL

    base = benchmark()
    C = Box([-1.0, -1.0], [1.0, 1.0])
    V = Box([-READ_ERROR] * 2, [READ_ERROR] * 2)
    return Benchmark(
        id="thermal_two_zone_read",
        catalogue_id="A10",
        title=f"Linear two-zone thermal cell, comfort band for {READ_STEPS} steps, both "
        f"temperatures read with an error of at most {READ_ERROR:g}",
        system=base.system,
        sets={"X": C, "X0": C, "U": base.sets["U"], "W": Box([-0.4, -0.4], [0.4, 0.4]), "V": V},
        spec=Specification(
            OUTPUT_SAFETY_CONTROL,
            {"safe_output": C},
            description=f"y = x in C = [-1, 1]^2 at steps 0..{READ_STEPS}, every disturbance in "
            "W, state read with an error in V",
            horizon=float(READ_STEPS),
        ),
        tags={"linear", "control", "disturbance", "python_only"},
        source=base.source,
        setup={
            **dict(base.setup),
            "steps": READ_STEPS,
            "measured": f"both temperatures at every step, with an error in V = "
            f"[-{READ_ERROR:g}, {READ_ERROR:g}]^2 (sets['V']), also at the start",
            "reading_error": "ddma's choice (batch H2 of the comparison, 2026-12-18; not in "
            "the manuscript)",
        },
        reported={},
        status="verified",
        notes=(
            "The manuscript asks for safety for ever with exact measurements; the horizon, the "
            "reading error and X0 = C are ddma's choices.",
            "The manuscript states no state set; X is the comfort band C.",
        ),
    )
