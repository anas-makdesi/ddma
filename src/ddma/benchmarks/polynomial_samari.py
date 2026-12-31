"""C9 ``polynomial_samari``, ``polynomial_samari_reach``: a double integrator with a quadratic
term (Samari, Zaker and Lavaei, L4DC 2025; the system is taken there from [guo2020learning]).

Source: [samari2025abstraction], Sec. 4; the dynamics are printed only in the extended version
arXiv:2412.03892v1 (Sec. 4, eq. (4.1)). Discrete time, :math:`\\tau = 0.2`, no disturbance:

.. math::

    x_1^+ = x_1 + \\tau x_2, \\qquad x_2^+ = x_2 + \\tau (x_1^2 + u), \\qquad u \\in [-2.5, 2.5].

Two problems: stay in :math:`[-0.5, 0.5]^2`; and from :math:`[-1, -0.6] \\times [-1, -0.5]` reach
:math:`[0.7, 1]^2` while avoiding :math:`[-0.5, 0.5] \\times [-1, 0.5]`.
"""

import numpy as np

from ..core.system.statespace import DiscreteTimeSystem
from ._record import Benchmark, Box, Source, Specification

TAU = 0.2
U = Box([-2.5], [2.5])
SAFE = Box([-0.5, -0.5], [0.5, 0.5])
X_REACH = Box([-1.0, -1.0], [1.0, 1.0])
START = Box([-1.0, -1.0], [-0.6, -0.5])
TARGET = Box([0.7, 0.7], [1.0, 1.0])
OBSTACLE = Box([-0.5, -1.0], [0.5, 0.5])


def dynamics(x, u, w=None):
    """Successors for rows of ``x`` (k, 2) and ``u`` (k, 1); no disturbance."""
    x1, x2 = x[:, 0], x[:, 1]
    return np.stack([x1 + TAU * x2, x2 + TAU * (x1**2 + u[:, 0])], axis=1)


def _entry(bid, title, X, spec, notes=(), initial=None) -> Benchmark:
    return Benchmark(
        id=bid,
        catalogue_id="C9",
        title=title,
        system=DiscreteTimeSystem(
            dynamics, X, U, initial=initial, state_names=("x1", "x2"), input_names=("u",),
            name="double integrator with a quadratic term",
        ),
        sets={"X": X, "U": U, "X_data": X, "U_data": U},
        spec=spec,
        tags={"nonlinear", "polynomial", "deterministic", "bounded_derivatives"},
        source=Source(
            "samari2025abstraction",
            "Sec. 4 (sets, unnumbered); dynamics in eq. (4.1) of the extended version",
            "arXiv:2412.03892v1; system from [guo2020learning]",
        ),
        setup={**({"X0_source": "Sec. 4"} if initial is not None else {}),
               "tau": TAU, "samples": 9, "monomials": "degree 1 and 2", "mu": 0.01, "delta": 1e-3,
               "gamma": 0.99, "eta_1": 0.99},
        reported={"P": ((5.5818, 1.6117), (1.6117, 6.1267)), "psi": 0.0014, "eps": 0.1831},
        status="partial",
        notes=("The recorded trajectories and the symbolic inputs are not printed.", *notes),
    )  # fmt: skip


def benchmark_safety() -> Benchmark:
    """The safety problem of [samari2025abstraction], Sec. 4."""
    return _entry(
        "polynomial_samari",
        "Double integrator with a quadratic term, safety (Samari et al. 2025)",
        SAFE,
        Specification("safety", {"safe": SAFE}, description="stay in [-0.5, 0.5]^2"),
    )


def benchmark_reach() -> Benchmark:
    """The reach-while-avoid problem of [samari2025abstraction], Sec. 4."""
    return _entry(
        "polynomial_samari_reach",
        "Double integrator with a quadratic term, reach-while-avoid (Samari et al. 2025)",
        X_REACH,
        Specification(
            "reach_avoid",
            {"target": TARGET, "avoid": OBSTACLE},
            description="reach [0.7, 1]^2 from [-1, -0.6] x [-1, -0.5], avoid "
            "[-0.5, 0.5] x [-1, 0.5], stay in [-1, 1]^2",
        ),
        (
            "The state set [-1, 1]^2 is read off Fig. 2 of the source; it is not stated. "
            "From part of the start set every input leaves it in the first step.",
        ),
        START,
    )
