"""Linear system with six states and an unknown disturbance (Samari, Sandberg, Johansson,
Lavaei 2026, Section V), as a finite-horizon output-safety control problem.

The matrices and the disturbance are those of `samari2026hierarchical`. The source steers the
first two states (a position in the plane) around obstacles whose coordinates it does not print. The
specification here is ddma's choice: hold the position near :math:`(1, 1)` for
:data:`STEPS` steps, from states near a steady one. The input is needed for it: without an input the
system goes to the origin.
"""

import numpy as np

from ..core.system.statespace import LinearSystem
from ._record import Benchmark, Box, Source, Specification
from .building_control import OUTPUT_SAFETY_CONTROL

A = np.array(
    [
        [0.82, 0.10, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.78, 0.12, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.75, 0.10, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.72, 0.08, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.70, 0.10],
        [0.05, 0.0, 0.0, 0.0, 0.0, 0.68],
    ]
)
B = np.array([[0.68, 0.34, 0.17, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.34, 0.68, 0.34]]).T
#: direction of the disturbance (the source: :math:`w = \\xi (0, 0, 1, 0, 0, 1)`)
E = np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]]).T
#: bound of :math:`|\\xi|`
XI_MAX = 1e-3
#: horizon in steps (ddma's choice)
STEPS = 20
#: centre of the initial set: the steady state with position (1, 1), rounded (ddma's choice)
CENTRE = np.array([1.0, 1.0, 1.5, 3.55, 4.77, 2.07])


def benchmark() -> Benchmark:
    """The six-state system of `samari2026hierarchical` with ddma's safety specification."""
    X0 = Box(CENTRE - 0.2, CENTRE + 0.2)
    U = Box([-3.0, -3.0], [3.0, 3.0])
    W = Box([-XI_MAX], [XI_MAX])
    system = LinearSystem(
        A=A,
        B=B,
        E=E,
        C=np.eye(6)[:2],
        state_space=Box(np.full(6, -np.inf), np.full(6, np.inf)),
        input_space=U,
        disturbance=W,
        initial=X0,
        name="six states with a disturbance (Samari et al. 2026)",
        disturbance_names=("xi",),
    )
    return Benchmark(
        id="six_state_samari",
        catalogue_id="SAMARI6",
        title=f"Linear system with six states, position near (1, 1) for {STEPS} steps",
        system=system,
        sets={"X0": X0, "U": U, "W": W},
        spec=Specification(
            OUTPUT_SAFETY_CONTROL,
            {"safe_output": Box([0.5, 0.5], [1.5, 1.5])},
            description=f"|x_1 - 1| <= 0.5 and |x_2 - 1| <= 0.5 at steps 0..{STEPS}, every "
            "disturbance in W",
            horizon=float(STEPS),
        ),
        tags={"linear", "control", "stable", "disturbance", "python_only"},
        source=Source("samari2026hierarchical", "Section V (matrices, disturbance; unnumbered)"),
        setup={"steps": STEPS, "measured": "the state at every step", "X0_source": "ddma's choice"},
        reported={},
        status="verified",
        notes=(
            "The specification, X0 and U are ddma's choices: the source does not print its "
            "obstacles, sets or input bounds.",
        ),
    )
