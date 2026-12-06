"""A1 ``acc2d_l4dc``: cruise control with a leader at constant speed (L4DC 2021).

Source: Makdesi, Girard, Fribourg, L4DC 2021 [makdesi2021datadriven], Section 5.1, eq. (4):

.. math::

    d_{k+1} = d_k + (v_k - v_c) T_0, \\qquad
    v_{k+1} = v_k + \\alpha(u_k, v_k) T_0, \\qquad
    \\alpha(u, v) = u - M^{-1} (f_0 + f_1 v + f_2 v^2),

with :math:`f_0 = 52` N (as printed; the later papers use 51 N), :math:`f_1 = 1.2567` N s/m,
:math:`f_2 = 0.4342` N s²/m², :math:`M = 1370` kg, :math:`v_c = 20` m/s, :math:`T_0 = 0.1` s.
No disturbance. Safety: :math:`d \\in [10, 30]` m, :math:`v \\in [19, 21]` m/s; 300 data
points sampled in the safe set. Reproduction: ``reproductions/l4dc_acc.py``.
"""

import numpy as np

from ._record import Benchmark, Box, Noise, Source, Specification, System

VC, T0, M, F0, F1, F2 = 20.0, 0.1, 1370.0, 52.0, 1.2567, 0.4342
G_ACC = 9.82  # gravity used for the input range of the original experiment script
X_LO, X_HI = np.array([10.0, 19.0]), np.array([30.0, 21.0])
U_LO, U_HI = np.array([-0.4 * G_ACC]), np.array([0.4 * G_ACC])


def dynamics(x, u, w):
    """Successor of eq. (4) for a batch of states ``x`` (K, 2) and inputs ``u`` (K, 1)."""
    d, v = x[:, 0], x[:, 1]
    a = u[:, 0] - (F0 + F1 * v + F2 * v**2) / M
    return np.stack([d + (v - VC) * T0, v + a * T0], axis=1)


def benchmark() -> Benchmark:
    """The L4DC 2021 cruise-control benchmark."""
    safe = Box(X_LO, X_HI)
    return Benchmark(
        id="acc2d_l4dc",
        catalogue_id="A1",
        title="Cruise control, leader at constant speed",
        system=System(
            dynamics,
            "discrete",
            n_x=2,
            n_u=1,
            n_w=0,
            state_names=("d", "v"),
            input_names=("u",),
        ),
        sets={"X": safe, "U": Box(U_LO, U_HI), "X_data": safe, "U_data": Box(U_LO, U_HI)},
        noise=Noise(),
        spec=Specification(
            "safety", {"safe": safe}, description="keep d in [10, 30] m and v in [19, 21] m/s"
        ),
        tags={"monotone", "nonlinear", "polynomial", "deterministic"},
        source=Source(
            "makdesi2021datadriven",
            "Section 5.1, eq. (4)",
            "friction values from [nilsson2016correct]",
        ),
        setup={
            "n_data": 300,
            "partition": "induced by the data (one breakpoint per sample coordinate)",
            "parameters": {"v_c": VC, "T0": T0, "M": M, "f0": F0, "f1": F1, "f2": F2},
        },
        reported={"time_abstraction_s": 923.0, "time_invariant_s": 341.0},
        status="partial",
        notes=(
            "The input set is not stated in the paper. U = [-0.4 g, 0.4 g] with g = 9.82 is "
            "taken from the original experiment script, as in reproductions/l4dc_acc.py.",
            "Times reported with MATLAB R2020b on a 2.9 GHz Intel Core i7.",
        ),
    )
