"""C8 ``mountain_car``: an underpowered car that must swing back to climb a hill.

Source: Coppola, Peruffo and Mazo [coppola2026datadriven], Sec. 6 (unnumbered sets; read in the
arXiv version 2402.10668v2), who adapt the mountain car of Gymnasium. The state is the position
:math:`p` and the velocity :math:`v` on :math:`X = [-1.2, 0.6] \\times [-0.07, 0.07]`. One step
of the car with the push :math:`u \\in [-1, 1]` is

.. math::

    v^+ = \\mathrm{clip}(v + 0.001 u - 0.0025 \\cos(3 p), \\pm 0.07), \\quad
    p^+ = \\mathrm{clip}(p + v^+, [-1.2, 0.6]),

and :math:`v^+` is set to 0 when the car hits the left wall (:math:`p^+ = -1.2`,
:math:`v^+ < 0`). The entry is the source's held system: the input is kept for 50 steps and the
state is seen after them. The goal is :math:`p \\ge 0.5`, within 250 steps of the car (5 moves).

- The source does not print the dynamics; they are those of Gymnasium's ``MountainCar-v0`` (read
  in its source code), with ``action - 1`` as :math:`u`.
- The source uses two inputs (its factor :math:`|U|^H` is 32 for :math:`H = 5`) and does not say
  which. The entry takes full push left and right, the ends of :math:`U`, which gives its
  numbers (``reproductions/automatica2026_coppola.py``).
- The game of Gymnasium ends at the goal. Here the car drives on, which also matches the
  source's numbers; a car that has reached the goal between two moves may have left it again.
- The comparison's reach task counts moves of 50 steps; it does not impose the 250 steps.
- The source states no initial set: every state of :math:`X` is a start.
"""

import numpy as np

from ..core.geometry.sets import Box
from ..core.system.statespace import DiscreteTimeSystem
from ._record import Benchmark, Source, Specification

X = Box([-1.2, -0.07], [0.6, 0.07])
U = Box([-1.0], [1.0])
TARGET = Box([0.5, -0.07], [0.6, 0.07])
#: steps of the car per move
HOLD = 50
#: moves in the source's 250 steps
MOVES = 5
#: the two inputs of the source (its values are not printed)
INPUTS = ((-1.0,), (1.0,))
#: edges of the source's position regions R1 .. R5 and G
POSITION_EDGES = (-1.2, -0.86, -0.52, -0.18, 0.16, 0.5, 0.6)


def car_step(p, v, u):
    """One step of the car (arrays of one length)."""
    v = np.clip(v + 0.001 * u - 0.0025 * np.cos(3.0 * p), -0.07, 0.07)
    p = np.clip(p + v, -1.2, 0.6)
    return p, np.where((p <= -1.2) & (v < 0), 0.0, v)


def dynamics(x, u, w=None):
    """:data:`HOLD` steps with the input held, for batches ``x`` (k, 2), ``u`` (k, 1); there is
    no disturbance (``w`` is ignored)."""
    x, u = np.atleast_2d(np.asarray(x, float)), np.atleast_2d(np.asarray(u, float))
    p, v = x[:, 0], x[:, 1]
    for _ in range(HOLD):
        p, v = car_step(p, v, u[:, 0])
    return np.stack([p, v], axis=1)


def benchmark() -> Benchmark:
    """The held mountain car of [coppola2026datadriven], Sec. 6, as a reach problem."""
    return Benchmark(
        id="mountain_car",
        catalogue_id="C8",
        title="Mountain car, input held for 50 steps, reach the top of the hill",
        system=DiscreteTimeSystem(
            dynamics,
            X,
            U,
            state_names=("p", "v"),
            input_names=("u",),
            name="mountain car",
        ),
        sets={"X": X, "U": U},
        spec=Specification(
            "reach_avoid", {"target": TARGET}, description="reach p >= 0.5, staying in X"
        ),
        tags={"nonlinear"},
        source=Source(
            "coppola2026datadriven",
            "Sec. 6, Mountain Car (unnumbered sets)",
            "read in the arXiv version 2402.10668v2; dynamics from Gymnasium's MountainCar-v0",
        ),
        setup={
            "hold_steps": HOLD,
            "moves": MOVES,
            "inputs": INPUTS,
            "position_edges": POSITION_EDGES,
            "n_runs": 1_000_000,
            "memory": 2,
            "beta": 1e-3,
        },
        reported={"words": 1283, "complexity": 633, "epsilon": 7.49e-4, "failure": 2.40e-2},
        status="partial",
        notes=(
            "Not printed in the source: the dynamics (Gymnasium's), the two inputs (here full "
            "push left and right), whether a car stops at the goal (here it does not).",
            "The source allows 250 steps (5 moves); the comparison's reach task does not impose "
            "that bound.",
        ),
    )
