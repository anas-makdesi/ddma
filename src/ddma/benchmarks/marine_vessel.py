"""C7 ``marine_vessel``: a ship that must reach a target region with a given heading.

Source: Devonport, Saoud and Arcak [devonport2021symbolic], Sec. IV (read in the arXiv source
2104.13901). The state is the position :math:`(x_1, x_2)` and the heading :math:`x_3`, the
input the surge velocity, sway velocity and yaw rate:

.. math::

    \\dot x_1 = u_1 \\cos x_3 - u_2 \\sin x_3, \\quad
    \\dot x_2 = u_1 \\sin x_3 + u_2 \\cos x_3, \\quad \\dot x_3 = u_3,

on :math:`X = [0, 10] \\times [0, 6.5] \\times [-\\pi, \\pi]`,
:math:`U = [0, 0.18] \\times [-0.05, 0.05] \\times [-0.1, 0.1]`, sampled every 5 s. The
source also prints disturbances :math:`d_i` but gives no set for them, and its method is for
deterministic systems: the entry takes :math:`d = 0`. The goal is to reach
:math:`X_T = [7, 10] \\times [0, 6.5] \\times [\\pi/3, 2\\pi/3]` in less than two minutes
(24 periods) and to avoid :math:`[2, 2.5] \\times [0, 3]` and
:math:`[5, 5.5] \\times [3.5, 6.5]` (every heading).

- The source prints the second equation as :math:`\\dot x_2 = u_2 \\sin x_3 + u_2 \\cos x_3`; the
  entry uses :math:`u_1 \\sin x_3`, as Meyer, Devonport and Arcak [meyer2021interval],
  eq. (10.4), whose example this is (there with a disturbance and a period of 3 s:
  ``reproductions/book2021_meyer_vessel.py``).
- The heading is an angle, but the entry keeps the interval of the source: a run that turns
  past :math:`\\pm\\pi` leaves :math:`X`.
- The comparison's reach task counts periods to the target; it does not impose the two minutes.
- The source states no initial set. ``X0`` holds the two states its Fig. 2 starts from.

The sampled system is the exact solution (:func:`flow`).
"""

import numpy as np

from ..core.geometry.sets import Box, FiniteSet, UnionSet
from ..core.system.statespace import ContinuousTimeSystem
from ._record import Benchmark, Source, Specification

X = Box([0.0, 0.0, -np.pi], [10.0, 6.5, np.pi])
U = Box([0.0, -0.05, -0.1], [0.18, 0.05, 0.1])
#: pi/3 and 2 pi/3 are moved outward by one rounding step: the edges of a uniform heading grid
#: that divides [-pi, pi] at pi/3 round to the other side, and the cell would fall out
TARGET = Box(
    [7.0, 0.0, np.nextafter(np.pi / 3, 0.0)], [10.0, 6.5, np.nextafter(2 * np.pi / 3, 4.0)]
)
OBSTACLES = (
    Box([2.0, 0.0, -np.pi], [2.5, 3.0, np.pi]),
    Box([5.0, 3.5, -np.pi], [5.5, 6.5, np.pi]),
)
#: sampling period of the source (s)
TAU = 5.0
#: periods in the source's two minutes
STEPS = 24
#: start states of the two runs of the source's Fig. 2
STARTS = ((0.1, 0.1, -np.pi / 3), (4.5, 6.0, 0.0))


def vector_field(x, u, w=None):
    """The kinematic model for batches ``x`` (k, 3), ``u`` (k, 3); no disturbance (``w`` is
    ignored)."""
    x = np.atleast_2d(np.asarray(x, float))
    u = np.atleast_2d(np.asarray(u, float))
    c, s = np.cos(x[:, 2]), np.sin(x[:, 2])
    turn = np.broadcast_to(u[:, 2], c.shape)
    return np.stack([u[:, 0] * c - u[:, 1] * s, u[:, 0] * s + u[:, 1] * c, turn], axis=1)


def flow(x, u, tau=TAU):
    """Exact solution at time ``tau`` with the input held constant [elementary]: with
    :math:`S = \\int_0^\\tau \\sin(x_3 + u_3 t) dt` and :math:`C` the same for the cosine,
    :math:`x_1^+ = x_1 + u_1 C - u_2 S`, :math:`x_2^+ = x_2 + u_1 S + u_2 C`,
    :math:`x_3^+ = x_3 + u_3 \\tau`."""
    x = np.atleast_2d(np.asarray(x, float))
    u = np.atleast_2d(np.asarray(u, float))
    half = 0.5 * u[:, 2] * tau
    # the mean of sin and cos over the turn: value at the middle times sin(h) / h
    mean = tau * np.sinc(half / np.pi)
    mid = x[:, 2] + half
    S, C = mean * np.sin(mid), mean * np.cos(mid)
    return np.stack(
        [
            x[:, 0] + u[:, 0] * C - u[:, 1] * S,
            x[:, 1] + u[:, 0] * S + u[:, 1] * C,
            x[:, 2] + u[:, 2] * tau,
        ],
        axis=1,
    )


def benchmark() -> Benchmark:
    """The marine vessel of [devonport2021symbolic], Sec. IV, as a reach-avoid problem."""
    X0 = FiniteSet([list(s) for s in STARTS])
    return Benchmark(
        id="marine_vessel",
        catalogue_id="C7",
        title="Marine vessel, reach a region with a given heading (continuous time, 5 s steps)",
        system=ContinuousTimeSystem(
            vector_field,
            X,
            U,
            initial=X0,
            state_names=("x1", "x2", "x3"),
            input_names=("u1", "u2", "u3"),
            name="marine vessel",
        ),
        sets={"X": X, "U": U, "X0": X0},
        spec=Specification(
            "reach_avoid",
            {"target": TARGET, "avoid": UnionSet(OBSTACLES)},
            description="reach [7, 10] x [0, 6.5] x [pi/3, 2 pi/3], avoid two boxes, stay in X",
        ),
        tags={"nonlinear", "continuous_time"},
        source=Source(
            "devonport2021symbolic",
            "Sec. IV (unnumbered dynamics and sets)",
            "read in the arXiv source 2104.13901; dynamics as meyer2021interval, eq. (10.4)",
        ),
        setup={
            "tau": TAU,
            "steps": STEPS,
            "cells": (15, 15, 15),
            "inputs_per_axis": 4,
            "X0_source": "not stated; the start states of the two runs of Fig. 2",
        },
        reported={"controllable_percent_more_than": 92.0, "n_samples_per_pair": 23655},
        status="partial",
        notes=(
            "The printed second equation has u2 sin x3 where the model has u1 sin x3.",
            "The source reaches the target in less than two minutes; the comparison's reach "
            "task does not impose that bound.",
        ),
    )
