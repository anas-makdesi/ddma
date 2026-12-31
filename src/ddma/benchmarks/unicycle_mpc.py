"""A11 ``unicycle_mpc_safe`` and ``unicycle_mpc_online``: kinematic vehicle for safe MPC.

Sources: [makdesi2023safe], Section 5, eq. (13), and [makdesi2024online], Section 5,
eq. (17). Both use

.. math::

    \\dot x = v \\cos\\theta + w_1, \\quad \\dot y = v \\sin\\theta + w_2, \\quad
    \\dot\\theta = \\frac{v}{L} \\tan\\delta + w_3,

with :math:`L = 0.1` m and inputs :math:`(v, \\delta)`.

- ``unicycle_mpc_safe`` (2023): :math:`\\theta \\in [-\\pi/2, \\pi/2]`,
  :math:`\\delta \\in [-1, 1]`, :math:`v \\in [0.025, 0.5]`, :math:`w \\in [-0.05, 0.05]^3`;
  a 2 x 5 m area with a 1 x 0.5 m obstacle 2.5 m from the left side; start (0.3, 0.3),
  target (4.5, 0.5). The source discretises by Euler without giving the step: the entry is
  the vector field.
- ``unicycle_mpc_online`` (2024): Euler with :math:`dT = 0.2` s,
  :math:`\\theta \\in [-\\pi, \\pi]`, :math:`\\delta \\in [-\\pi/4, \\pi/4]`,
  :math:`v \\in (0, 2]`, :math:`d \\in [-0.05, 0.05]^3`; data only for :math:`v \\le 1`; a
  5 x 5 m area, four regions to visit in order, repeatedly, avoiding obstacles.

The obstacle and region coordinates are drawn only in the figures. ``unicycle_mpc_online`` is
reproduced in ``reproductions/adhs2024_online_mpc.py`` (layout read off Fig. 4 there).
"""

import numpy as np

from ..core.geometry.sets import UnionSet
from ..core.system.statespace import ContinuousTimeSystem, DiscreteTimeSystem
from ..core.system.timedomain import DiscreteTime, SampledFrom
from ._record import Benchmark, Box, Source, Specification

#: the step is one explicit Euler step taken as the system (no claim about the
#: continuous-time model, :class:`~ddma.core.SampledFrom`)
EULER_STEP = SampledFrom("approximation", "one explicit Euler step")

L = 0.1
DT = 0.2


def vector_field(x, u, w):
    """Right-hand side of eq. (13) / (17) for batches ``x`` (K, 3) = (x, y, theta),
    ``u`` (K, 2) = (v, delta), ``w`` (K, 3)."""
    th, v, de = x[:, 2], u[:, 0], u[:, 1]
    return np.stack([v * np.cos(th), v * np.sin(th), v / L * np.tan(de)], axis=1) + w


def euler(x, u, w):
    """Euler step of eq. (17) with dT = 0.2 s."""
    return x + DT * vector_field(x, u, w)


_NAMES = {
    "state_names": ("x", "y", "theta"),
    "input_names": ("v", "delta"),
    "disturbance_names": ("w1", "w2", "w3"),
}


def benchmark_safe() -> Benchmark:
    """The obstacle-avoidance case study of [makdesi2023safe]."""
    X = Box([0.0, 0.0, -np.pi / 2], [5.0, 2.0, np.pi / 2])
    U = Box([0.025, -1.0], [0.5, 1.0])
    # start position (0.3, 0.3) of Sec. 5; the source states no initial heading
    X0 = Box([0.3, 0.3, -np.pi / 2], [0.3, 0.3, np.pi / 2])
    return Benchmark(
        id="unicycle_mpc_safe",
        catalogue_id="A11",
        title="Unicycle around one obstacle (safe learning-based MPC)",
        system=ContinuousTimeSystem(
            vector_field,
            X,
            U,
            disturbance=Box(-0.05 * np.ones(3), 0.05 * np.ones(3)),
            initial=X0,
            **_NAMES,
        ),
        sets={"X": X, "U": U},
        spec=Specification(
            "reach_avoid",
            {},
            description="from (0.3, 0.3) reach (4.5, 0.5) avoiding a 1 x 0.5 m obstacle 2.5 m "
            "from the left side of a 2 x 5 m area and all walls but the right one (v > 0, the "
            "vehicle cannot stop); obstacle coordinates in Fig. 2 only",
        ),
        tags={"nonlinear", "bounded_derivatives", "bounded_noise", "continuous_time"},
        source=Source("makdesi2023safe", "Section 5, eq. (13)"),
        setup={
            "n_data": 10**6,
            "cells_per_variable": 30,
            "variables_modelled": "theta, delta, v (dynamics do not depend on x, y)",
            "workspace_grid": "x axis 100 sections, y axis 40 sections",
            "start": [0.3, 0.3],
            "X0_source": "Section 5: starting position x0 = (0.3, 0.3); heading not stated",
            "target": [4.5, 0.5],
            "cost": "sum of distances to the target, eq. (14)",
            "L": L,
        },
        reported={"time_overapproximation_s": 2.78, "time_invariant_s": 871.88},
        status="partial",
        notes=(
            "The obstacle coordinates are given only in Fig. 2; the entry has no avoid set.",
            "The x and y ranges [0, 5] x [0, 2] are read from the 2 x 5 m area of Fig. 2.",
            "The source discretises by Euler but does not state the step.",
            "The source does not say how the data and disturbances were drawn.",
            "The initial set X0 fixes the start position (0.3, 0.3) and leaves the heading "
            "free in [-pi/2, pi/2], since the source does not state it.",
        ),
    )


#: Regions of [makdesi2024online] Fig. 4 in visiting order, and its obstacles, as (x, y)
#: intervals in m. Drawn only in the figure: read off it, with its walls one cell (0.1 m)
#: outside [0, 5]^2, an offset removed here (``reproductions/adhs2024_online_mpc.py``).
REGIONS = {
    "red": ((0.0, 1.0), (1.0, 2.0)),
    "yellow": ((4.0, 5.0), (3.0, 4.0)),
    "green": ((0.0, 1.0), (3.0, 4.0)),
    "blue": ((4.0, 5.0), (1.0, 2.0)),
}
OBSTACLES = (((0.0, 1.5), (2.0, 3.0)), ((3.5, 5.0), (2.0, 3.0)))
#: Start of the reproduction (centre of the red region, heading east; not in the source).
START = (0.5, 1.5, 0.0)


def _plane_box(xy):
    """A region of the plane as a box of states (any heading)."""
    (a, b), (c, d) = xy
    return Box([a, c, -np.pi], [b, d, np.pi])


def benchmark_online() -> Benchmark:
    """The sequenced-visits case study of [makdesi2024online]."""
    X = Box([0.0, 0.0, -np.pi], [5.0, 5.0, np.pi])
    U = Box([0.0, -np.pi / 4], [2.0, np.pi / 4])
    return Benchmark(
        id="unicycle_mpc_online",
        catalogue_id="A11",
        title="Unicycle visiting four regions (online learning for safe MPC)",
        system=DiscreteTimeSystem(
            euler,
            X,
            U,
            disturbance=Box(-0.05 * np.ones(3), 0.05 * np.ones(3)),
            time=DiscreteTime(period=DT, sampled_from=EULER_STEP),
            **_NAMES,
        ),
        sets={"X": X, "U": U, "X_data": X, "U_data": Box([0.0, -np.pi / 4], [1.0, np.pi / 4])},
        spec=Specification(
            "ltl",
            {
                **{name: _plane_box(xy) for name, xy in REGIONS.items()},
                "avoid": UnionSet([_plane_box(xy) for xy in OBSTACLES]),
            },
            description="visit the four regions in the order red, yellow, green, blue, ten "
            "times, avoiding obstacles (coordinates read off Fig. 4)",
        ),
        tags={"nonlinear", "bounded_derivatives", "bounded_noise", "euler"},
        source=Source("makdesi2024online", "Section 5, eq. (17)"),
        setup={
            "n_data_offline": 10**4,
            "cells_per_variable": 40,
            "window": "11 x 11",
            "workspace_grid": "50 x 50 cells on 5 x 5 m",
            "L": L,
            "dT": DT,
            # the closed-loop scenario of the online_control comparison task
            "visit_order": list(REGIONS),
            "laps": 10,
            "start": list(START),
            "start_source": "not in the source: centre of the red region, heading east",
            "periodic": {"theta": 2 * np.pi},
        },
        reported={
            "time_update_overapproximation_ms": 1.7,
            "time_abstraction_and_controller_s": 424.0,
            "time_update_estimation_ms": 80.0,
            "learning_rate_step": 1e-3,
        },
        status="partial",
        notes=(
            "The coordinates of the regions and obstacles are given only in Fig. 4; the "
            "entry's sets are read off it (walls one cell outside [0, 5]^2 there, offset "
            "removed). The source states the task in words, not as a formula; the obstacles "
            "are open in the reproduction, the avoid set here is their closure.",
            "v lies in (0, 2] in the source; the box includes v = 0. Offline data use "
            "v in (0, 1] (U_data).",
            "The x and y ranges [0, 5]^2 are read from the 5 x 5 m area.",
            "The source does not say how the data and disturbances were drawn.",
        ),
    )
