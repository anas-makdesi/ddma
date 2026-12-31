"""A2 ``acc3d_adhs``: cruise control with additive disturbances (ADHS 2021).

Source: Makdesi, Girard, Fribourg, ADHS 2021 [makdesi2021efficient], Section 5, eq. (7):

.. math::

    d(k+1) &= d(k) + (v_1(k) - v_2(k)) T_0 + w_1(k), \\\\
    v_1(k+1) &= v_1(k) + \\alpha(u(k), v_1(k)) T_0 + w_2(k), \\\\
    v_2(k+1) &= v_2(k) + w_3(k),

with :math:`\\alpha(u, v) = u - M^{-1}(f_0 + f_1 v + f_2 v^2)`, :math:`f_0 = 51` N,
:math:`f_1 = 1.2567` N s/m, :math:`f_2 = 0.4342` N s²/m², :math:`M = 1370` kg,
:math:`T_0 = 0.5` s. The entry uses the paper's monotone coordinates
:math:`x = (d, v_1, -v_2)`, in which the data domain :math:`X_D` is printed; the third
disturbance then enters as :math:`+w_3` with the sign absorbed (:math:`W` is symmetric).
Specification: assume-guarantee contract (8). Reproduction: ``reproductions/adhs_acc.py``.
"""

import numpy as np

from ..core.system.statespace import DiscreteTimeSystem
from ._record import Benchmark, Box, Source, Specification

T0, M, F0, F1, F2 = 0.5, 1370.0, 51.0, 1.2567, 0.4342
XD_LO, XD_HI = np.array([-100.0, 10.0, -22.0]), np.array([0.0, 30.0, -18.0])
UD_LO, UD_HI = np.array([-3.0]), np.array([3.0])
W_BOUND = 0.1
INNER_X_LO, INNER_X_HI = np.array([-80.0, 15.0, -21.5]), np.array([-20.0, 25.0, -18.5])
INNER_U_LO, INNER_U_HI = np.array([-2.5]), np.array([2.5])


def dynamics(x, u, w):
    """Successor of eq. (7) in the coordinates (d, v1, -v2), for batches of shape (K, .)."""
    d, v1, mv2 = x.T
    a = u[:, 0] - (F0 + F1 * v1 + F2 * v1**2) / M
    return np.stack([d + (v1 + mv2) * T0, v1 + a * T0, mv2], axis=1) + w


def benchmark() -> Benchmark:
    """The ADHS 2021 cruise-control benchmark."""
    inf = np.inf
    X = Box(XD_LO, XD_HI)
    U = Box(UD_LO, UD_HI)
    return Benchmark(
        id="acc3d_adhs",
        catalogue_id="A2",
        title="Cruise control with additive disturbances",
        system=DiscreteTimeSystem(
            dynamics,
            X,
            U,
            disturbance=Box(-W_BOUND * np.ones(3), W_BOUND * np.ones(3)),
            state_names=("d", "v1", "-v2"),
            input_names=("u",),
            disturbance_names=("w1", "w2", "w3"),
        ),
        sets={"X": X, "U": U, "X_data": X, "U_data": U},
        spec=Specification(
            "assume_guarantee",
            {
                "assumption": Box([-inf, -inf, INNER_X_LO[2]], [inf, inf, INNER_X_HI[2]]),
                "guarantee": Box(
                    [INNER_X_LO[0], INNER_X_LO[1], -inf], [INNER_X_HI[0], INNER_X_HI[1], inf]
                ),
            },
            description="if -v2 stays in [-21.5, -18.5], keep d in [-80, -20] and v1 in [15, 25]",
        ),
        tags={"monotone", "nonlinear", "polynomial", "bounded_noise"},
        source=Source(
            "makdesi2021efficient",
            "Section 5, eq. (7); contract (8) in Section 5.2",
            "friction values from [nilsson2016correct]",
        ),
        setup={
            "data_law": "uniform",
            "partition_state": {"N": (30, 30, 20), "inner_lo": INNER_X_LO, "inner_hi": INNER_X_HI},
            "partition_input": {"M": 12, "inner_lo": INNER_U_LO, "inner_hi": INNER_U_HI},
            "n_data_experiment_1": tuple(k * 10**5 for k in range(1, 9)),
            "n_data_experiment_2": 10**4,
            "n_data_synthesis": 10**6,
            "parameters": {"T0": T0, "M": M, "f0": F0, "f1": F1, "f2": F2},
        },
        reported={},
        status="verified",
        notes=(
            "The paper reports its results as figures (Figs. 2-6) only.",
            "reproductions/adhs_script_params.py uses the original script's values instead "
            "(disturbance 0.05, inputs in [-4, 4]); those are not this entry.",
        ),
    )
