"""C4 ``pendulum_janssens``: frictionless pendulum swung up to the upright position.

Source: Janssens, Banse, Calbert and Jungers [janssens2025agile], Sec. IV-A (read in the arXiv
source 2504.03741, versions 1 and 2). The state is :math:`x = (\\theta, \\omega)` and

.. math::

    \\dot\\theta = \\omega, \\qquad \\dot\\omega = -\\frac{g}{l} \\sin\\theta + u,

with :math:`g = 9.81`, :math:`U = [-6, 6]`, initial set
:math:`I_1 = [-5\\pi/180, 5\\pi/180] \\times [-0.5, 0.5]`, target
:math:`F_1 = [\\pi - 17.5\\pi/180, \\pi + 17.5\\pi/180] \\times [-1, 1]`, no obstacles.

What the source does not print, and where ddma takes it from:

- the rod length :math:`l = 1` and the Jacobian bound: the authors' own script (Dionysos.jl,
  branch ``aj/memoire_update``, commit 5790e93, ``utils/Single pendulum nowrapper.jl``);
- the speed range :math:`\\omega \\in [-6, 6]` and the grid (cells of width 0.1 centred on
  multiples of 0.1, those inside :math:`X`: 93 x 119 cells): read off the drawing commands of
  the source's Fig. 2 (``figures/SP_effortnew.pdf``), which match the script's grid;
- the script's own pendulum problem is not Table I's (its defaults: :math:`U = [-3, 3]`,
  :math:`|\\omega| \\le 10`, target :math:`\\pi \\pm 30°`, durations 0.1 to 0.5), so it gives
  only :math:`l`, the 0.1 lattice, the input spacing and the matrix; the speed bound 6 rests on
  the figure alone (119 rows of cells fit any bound in [5.95, 6.05));
- the printed state set is :math:`X = [-\\pi, 2\\pi]` (one interval); the lower end of
  :math:`F_1` is printed :math:`\\pi - 17.5/180` (a missing :math:`\\pi`: the figure's 5 x 19
  target cells need :math:`\\pi - 17.5\\pi/180`).

The source's experiment (Table I) minimises the worst-case effort
:math:`\\sum u^2 \\tau + \\epsilon` with steps of 0.1, 0.15, 0.2, 0.25 or 0.3 s;
``reproductions/cdc2025_janssens.py`` regenerates it. This entry is the reach problem of that
experiment for the comparison: the harness samples it every 0.05 s (``setup["tau"]``, so that
each of the source's durations is a whole number of steps) with classical Runge-Kutta; methods
with durations hold an input for several such steps. The initial set is a box in the source;
the entry's ``X0`` holds its centre and four corners (ddma's choice, so the harness can count
the worst-case time from the source's initial states).
"""

import numpy as np

from ..core.geometry.sets import Box, FiniteSet
from ..core.system.statespace import ContinuousTimeSystem
from ._record import Benchmark, Source, Specification

G = 9.81
L_ROD = 1.0  # not printed; the authors' script (Dionysos.jl, branch aj/memoire_update)
OMEGA_MAX = 6.0  # not printed; Fig. 2 of the source (arXiv v2)
X = Box([-np.pi, -OMEGA_MAX], [2 * np.pi, OMEGA_MAX])
U = Box([-6.0], [6.0])
I1 = Box([-5 * np.pi / 180, -0.5], [5 * np.pi / 180, 0.5])
TARGET = Box([np.pi - 17.5 * np.pi / 180, -1.0], [np.pi + 17.5 * np.pi / 180, 1.0])
#: base sampling period of the harness: every duration of Table I is a whole number of steps
TAU = 0.05
#: the durations of Table I of the source, in steps of ``TAU``
DURATION_STEPS = (2, 3, 4, 5, 6)


def vector_field(x, u, w=None):
    """:math:`f((\\theta, \\omega), u) = (\\omega, -(g/l) \\sin\\theta + u)` for batches
    ``x`` (k, 2), ``u`` (k, 1); there is no disturbance (``w`` is ignored)."""
    x = np.atleast_2d(np.asarray(x, float))
    u = np.atleast_2d(np.asarray(u, float))
    return np.stack([x[:, 1], -(G / L_ROD) * np.sin(x[:, 0]) + u[:, 0]], axis=1)


def lipschitz_matrix() -> np.ndarray:
    """:math:`L` of [reissig2017feedback], Thm. VIII.5, for the pendulum:
    :math:`|\\partial f_1 / \\partial \\omega| = 1`,
    :math:`|\\partial f_2 / \\partial \\theta| = (g/l) |\\cos\\theta| \\le g/l`, zero diagonal
    [elementary]."""
    return np.array([[0.0, 1.0], [G / L_ROD, 0.0]])


def corners_and_centre(B: Box) -> np.ndarray:
    """The centre and the four corners of a 2-D box (rows)."""
    lo, hi = np.asarray(B.lo, float), np.asarray(B.hi, float)
    pts = [(lo + hi) / 2] + [np.array([a, b]) for a in (lo[0], hi[0]) for b in (lo[1], hi[1])]
    return np.array(pts)


def benchmark() -> Benchmark:
    """The pendulum of [janssens2025agile], Sec. IV-A, as a reach problem."""
    X0 = FiniteSet(corners_and_centre(I1).tolist())
    return Benchmark(
        id="pendulum_janssens",
        catalogue_id="C4",
        title="Frictionless pendulum swung up to the upright position (continuous time, "
        "steps of 0.05 s)",
        system=ContinuousTimeSystem(
            vector_field,
            X,
            U,
            initial=X0,
            state_names=("theta", "omega"),
            input_names=("u",),
            name="pendulum",
        ),
        sets={"X": X, "U": U, "X0": X0},
        spec=Specification(
            "reach_avoid",
            {"target": TARGET},
            description="from I1 = [-5, 5] deg x [-0.5, 0.5] reach [pi - 17.5 deg, pi + 17.5 "
            "deg] x [-1, 1], staying in X",
        ),
        tags={"nonlinear", "continuous_time"},
        source=Source(
            "janssens2025agile",
            "Sec. IV-A (unnumbered dynamics), Table I",
            "read in the arXiv source 2504.03741 v1 and v2; rod length, speed range and grid "
            "from the authors' Dionysos.jl script and the source's Fig. 2",
        ),
        setup={
            "parameters": {"g": G, "l": L_ROD},
            "tau": TAU,
            "duration_steps": DURATION_STEPS,
            "X0_source": "I1 = [-5 pi/180, 5 pi/180] x [-0.5, 0.5]; X0 holds its centre and "
            "four corners (ddma's choice)",
            "cost_source": "effort sum of u^2 tau + eps (Table I); the comparison counts time",
            "grid_source": "cells of width 0.1 centred on 0.1 Z^2, inside X (93 x 119)",
        },
        reported={"table_I_effort": {"0.15": 81.47, "mixed": 65.70}},
        status="partial",
        notes=(
            "Not printed in the source: l (1, the authors' script), the speed range "
            "(|omega| <= 6, the source's Fig. 2), the grid and the input points (the script).",
            "The printed target misses a pi in its lower end (pi - 17.5/180); the entry uses "
            "pi - 17.5 pi/180, as the source's Fig. 2.",
            "The source minimises effort; the comparison's reach task counts time to the "
            "target. reproductions/cdc2025_janssens.py regenerates the effort table.",
        ),
    )
