"""A3 ``acc3d_tac``: cruise control with an unknown monotone part (TAC 2024).

Source: Makdesi, Girard, Fribourg, IEEE TAC 2024 [makdesi2024datadriven], Section V-B,
eq. (38):

.. math::

    d(k+1) &= d(k) + (v_f(k) - v_l(k)) T_0, \\\\
    v_f(k+1) &= v_f(k) + \\gamma(u(k), v_f(k)) T_0, \\\\
    v_l(k+1) &= v_l(k) + w(k) T_0,

with :math:`\\gamma(u, v) = u - M_C^{-1}(f_0 + f_1 v + f_2 v^2)`, :math:`f_0 = 51` N,
:math:`f_1 = 1.2567` N s/m, :math:`f_2 = 0.4342` N s²/m², :math:`M_C = 1370` kg,
:math:`T_0 = 0.7` s, :math:`w \\in [-2, 2]` m/s², :math:`X = [-50, -5] \\times [0, 30] \\times
[5, 25]`, :math:`U = [-3, 3]`. The known part is :math:`g(x, u) = (d + (v_f - v_l) T_0, v_f,
v_l)`, the unknown part :math:`\\gamma(u, v_f) T_0`, increasing in :math:`u` and decreasing
in :math:`v_f`. Specification: the assume-guarantee contract (39) with bounds at the first
and last interior partition points :math:`\\alpha^j_1, \\alpha^j_{K_j}`. ddma reads (39)
step by step (decided with Anas, 16 Dec 2026; strong satisfaction of
``saoud2018composition``, Def. 5): at every step :math:`k`, if :math:`v_l` was in its bounds
at all steps before :math:`k`, then :math:`v_f` and :math:`d` are in theirs at all steps up to
:math:`k`. The safety controller of Sec. V-B keeps a controlled invariant and so meets this
reading; the printed "for ever => for ever" form follows from it (R-0080, new, reviewed).
Reproduction: ``reproductions/tac_acc.py``.
"""

import numpy as np

from ..core.system.statespace import DiscreteTimeSystem
from ._record import Benchmark, Box, Source, Specification

T0, M, F0, F1, F2 = 0.7, 1370.0, 51.0, 1.2567, 0.4342
X_LO, X_HI = np.array([-50.0, 0.0, 5.0]), np.array([-5.0, 30.0, 25.0])
U_LO, U_HI = np.array([-3.0]), np.array([3.0])
W_BOUND = 2.0
K_CELLS = 50
C_MARGIN = 0.005
A_KNOWN = np.array([[1.0, T0, -T0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def gamma(u, v):
    """Follower acceleration :math:`\\gamma(u, v)`."""
    return u - (F0 + F1 * v + F2 * v**2) / M


def known_part(x, u):
    """Known part :math:`g(x, u) = A x` of eq. (38)."""
    return x @ A_KNOWN.T


def dynamics(x, u, w):
    """Successor of eq. (38) for batches ``x`` (K, 3), ``u`` (K, 1), ``w`` (K, 1)."""
    zero = np.zeros(len(x))
    return known_part(x, u) + np.stack([zero, gamma(u[:, 0], x[:, 1]) * T0, w[:, 0] * T0], 1)


def benchmark() -> Benchmark:
    """The TAC 2024 cruise-control benchmark."""
    inf = np.inf
    alpha_1 = X_LO + C_MARGIN * (X_HI - X_LO)  # first and last interior partition points
    alpha_K = X_HI - C_MARGIN * (X_HI - X_LO)
    X = Box(X_LO, X_HI)
    U = Box(U_LO, U_HI)
    return Benchmark(
        id="acc3d_tac",
        catalogue_id="A3",
        title="Cruise control with an unknown monotone part",
        system=DiscreteTimeSystem(
            dynamics,
            X,
            U,
            disturbance=Box([-W_BOUND], [W_BOUND]),
            known_part=known_part,
            state_names=("d", "v_f", "v_l"),
            input_names=("u",),
            disturbance_names=("w",),
        ),
        sets={"X": X, "U": U, "X_data": X, "U_data": U},
        spec=Specification(
            "assume_guarantee",
            {
                "assumption": Box([-inf, -inf, alpha_1[2]], [inf, inf, alpha_K[2]]),
                "guarantee": Box([alpha_1[0], alpha_1[1], -inf], [alpha_K[0], alpha_K[1], inf]),
            },
            description="contract (39): if v_l stays in its bounds, keep v_f and d in theirs",
        ),
        tags={"monotone", "known_part", "nonlinear", "polynomial", "bounded_noise"},
        source=Source(
            "makdesi2024datadriven",
            "Section V-B, eq. (38), contract (39)",
            "also thesis Section 4.5.1 [makdesi2023thesis]; friction values from "
            "[nilsson2016correct]",
        ),
        setup={
            "data_law": "uniform",
            "n_data": 10**6,
            "K": K_CELLS,
            "c": C_MARGIN,
            "signs_unknown_part": "gamma increasing in u, decreasing in v_f",
            "parameters": {"T0": T0, "M_C": M, "f0": F0, "f1": F1, "f2": F2},
        },
        reported={"time_fit_s": 0.633},
        status="verified",
        notes=(
            "Eq. (38) prints v_l(l) in the first line; read as v_l(k).",
            "The paper uses the change of variable v_f' = -v_f; the entry keeps v_f and "
            "records the decreasing dependence instead.",
            "Reused with a 20 x 20 x 20 grid and 1e4 samples in [makdesi2026rectangular], "
            "Section VII-C (not part of this entry).",
        ),
    )
