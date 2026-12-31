"""``traffic_ring_saoud``: four road sections with traffic lights (a network of scalar linear
control systems with switched inputs).

Source: Saoud, Jagtap, Zamani and Girard [saoud2021compositional], Section 6.2, eq. (6.4) (read
as arXiv:2002.02014v2). The state :math:`x_i` is the number of vehicles in section :math:`i`,
the inputs are lights, :math:`u_j \\in \\{0, 1\\}`. With :math:`r = T v / l`,
:math:`T = 10/3600` h, :math:`v = 70` km/h, :math:`l = 0.25` km and :math:`q = 0.25`,

.. math::

    x_1^+ &= (1 - r/1.6) x_1 + 5 u_1, \\\\
    x_2^+ &= r x_1 + (1 - r - q) x_2 + r x_4, \\\\
    x_3^+ &= r x_2 + (1 - r - q) x_3 + 8 u_2, \\\\
    x_4^+ &= r x_3 + (1 - r - q) x_4 + 8 u_3.

The source prints :math:`1 + r - q` in the last line. With that sign section 4 leaves the safe
set within three steps from every state (at least 5, 11.5, 21.5, 36.7 vehicles; 25 are allowed), so
it is read as a misprint. Safe set :math:`[2, 25] \\times [5, 25]^3`.
"""

import itertools

import numpy as np

from ..core.system.statespace import LinearSystem
from ._record import Benchmark, Box, FiniteSet, Source, Specification

R = 10 / 3600 * 70 / 0.25
Q = 0.25
#: the point from which the source simulates (Fig. 8)
X_START = (14.0, 15.0, 20.0, 16.0)


def matrices():
    """``(A, B)`` of eq. (6.4), with the sign of the last diagonal entry corrected."""
    d = 1 - R - Q
    A = np.array([[1 - R / 1.6, 0, 0, 0], [R, d, 0, R], [0, R, d, 0], [0, 0, R, d]])
    B = np.zeros((4, 3))
    B[0, 0], B[2, 1], B[3, 2] = 5.0, 8.0, 8.0
    return A, B


def benchmark() -> Benchmark:
    """The four sections, to be kept in the safe set of the source."""
    A, B = matrices()
    S = Box([2.0, 5.0, 5.0, 5.0], [25.0] * 4)
    U = FiniteSet(np.array(list(itertools.product((0.0, 1.0), repeat=3))))
    return Benchmark(
        id="traffic_ring_saoud",
        catalogue_id="264",
        title="Four road sections with traffic lights",
        system=LinearSystem(A, B, state_space=S, input_space=U, name="traffic_ring"),
        sets={"X": S, "U": U},
        spec=Specification("safety", {"safe": S}, description="2 <= x_1 <= 25, 5 <= x_i <= 25"),
        tags={"linear", "network"},
        source=Source("saoud2021compositional", "Section 6.2, eq. (6.4) (arXiv:2002.02014v2)"),
        setup={"network": {"components": ((0,), (1,), (2,), (3,))}, "x_start": X_START},
        reported={},
        status="verified",
        notes=(
            "The last diagonal entry is printed 1 + Tv/l - q; read as 1 - Tv/l - q.",
            "The source states X = [0, 30]^4; X is the safe set here.",
        ),
    )
