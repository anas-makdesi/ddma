"""``road_girard``: five road sections with traffic lights at two entrances.

Source: Girard and Gössler [girard2020safety], Section 5, unnumbered equations. The state holds
the densities :math:`x_1, \\dots, x_5` (vehicles per section), and
:math:`\\dot x = A x + b_p` with

.. math::

    A = \\frac{v}{l} \\begin{bmatrix} -1 & & & & \\\\ 1 & -1 & & & \\\\ & \\frac12 & -1 & & \\\\
    & & 1 & -1 & \\\\ & & & 1 & -1 \\end{bmatrix}, \\qquad
    b_p = (r + r g_1, 0, 0, r g_2, 0),

:math:`r = 5000` vehicles per hour, :math:`g_1, g_2 \\in \\{0, 1\\}` the lights that are green:
half of the vehicles of section 2 leave the road, and new ones enter sections 1 and 4. The mode
is the input: 1 = first light green, 2 = second light green, 3 = both green. The specification
is the fourth row of Table 1: at most 32 vehicles per section, and never both lights red, so
that mode 0 of the source is left out.

The source prints neither :math:`v / l` nor the sampling period. Its printed source state is the
equilibrium with both lights green half of the time for :math:`v / l = 280` per hour (for
example 250 m at 70 km/h), and the curves of its Fig. 6 fit a period of 10 seconds: four
digits in sections 1 to 4, section 5 is drawn 1 % larger (``reproductions/acta2020_girard.py``).
"""

import numpy as np

from ..core.system.statespace import ContinuousTimeSystem
from ._record import Benchmark, Box, FiniteSet, Source, Specification

RATE = 280.0  # v / l per hour
INFLOW = 5000.0
TAU = 10 / 3600  # hours
LIMIT = 32.0

A = RATE * np.array(
    [
        [-1.0, 0, 0, 0, 0],
        [1, -1, 0, 0, 0],
        [0, 0.5, -1, 0, 0],
        [0, 0, 1, -1, 0],
        [0, 0, 0, 1, -1],
    ]
)
#: the constant inflow per mode 0 (both red), 1, 2, 3 (both green)
OFFSETS = INFLOW * np.array([[1.0, 0, 0, 0, 0], [2, 0, 0, 0, 0], [1, 0, 0, 1, 0], [2, 0, 0, 1, 0]])


def dynamics(x, u, w):
    """Vector field :math:`A x + b_p`, ``u[:, 0]`` the mode 1, 2 or 3."""
    mode = u[:, 0]
    if not np.all((mode == 1) | (mode == 2) | (mode == 3)):
        raise ValueError("the mode u must be 1, 2 or 3")
    return x @ A.T + OFFSETS[mode.astype(int)]


def benchmark() -> Benchmark:
    """The five-section road of [girard2020safety], at most 32 vehicles per section."""
    safe = Box([0.0] * 5, [LIMIT] * 5)
    modes = FiniteSet([[1.0], [2.0], [3.0]])
    return Benchmark(
        id="road_girard",
        catalogue_id="C246",
        title="Five road sections with two traffic lights",
        system=ContinuousTimeSystem(
            dynamics, safe, modes,
            state_names=tuple(f"x_{i}" for i in range(1, 6)), input_names=("mode",),
        ),
        sets={"X": safe, "U": modes},
        spec=Specification(
            "safety", {"safe": safe},
            description="at most 32 vehicles per section, never both lights red",
        ),
        tags={"linear", "switched", "incrementally_stable", "continuous_time"},
        source=Source(
            "girard2020safety", "Section 5, unnumbered equations",
            "the fourth row of Table 1; the same model with other numbers in "
            "[zamani2017scalable]",
        ),
        setup={
            "parameters": {"v_over_l": RATE, "inflow": INFLOW, "exit_share": 0.5},
            "tau": TAU,
            "source_state": [26.7857, 26.7857, 13.3929, 22.3214, 22.3214],
        },
        reported={"sequences_X_sharp": 120506, "sequences_X_natural": 191},
        status="verified",
        notes=(
            "v / l and the sampling period are not printed; they are inferred from the printed "
            "source state and from Fig. 6 (see the module).",
            "The lower bound 0 of the state set is ddma's: densities are never negative.",
        ),
    )  # fmt: skip
