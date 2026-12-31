"""P11 ``car_parking_1d`` and P12 ``car_parking_2d``: parking a car whose position is disturbed by
Gaussian noise.

Source: van Huijgevoort and Haesaert [vanhuijgevoort2020similarity], Sec. 6:

.. math::

    x^+ = 0.9 x + b u + w, \\qquad y = x, \\qquad w \\sim N(0, I), \\qquad u \\in [-1, 1]^n,

with :math:`b = 0.5` in one dimension and 0.7 in two. The car is to reach the parking spot
:math:`P_1` without entering :math:`P_2` before. The source's state set is the box
``setup["region"]``, which the noise can leave; here the car may drive anywhere, and a method with
a grid lays it over the region.
"""

import numpy as np

from ..core.geometry.sets import Box
from ..core.system.noise import GaussianNoise
from ..core.system.statespace import LinearSystem
from ..core.system.stochastic import StochasticSystem
from ._record import Benchmark, Source, Specification
from .random_linear import PROBABILISTIC

_NOTES = (
    "The target is half-open in the source and touches the forbidden set along a face; here both "
    "are closed, and they share only that face.",
    "The number of steps (40) and the input points -1, 0, 1 per input are not in the final text; "
    "they are those of the first arXiv version (Sec. 5 and its Fig. 8), and Fig. 1 agrees with "
    "them.",
)


def _entry(id, catalogue_id, title, b, X, target, avoid, cells, pairs, where) -> Benchmark:
    n = X.dim
    everywhere = Box(np.full(n, -np.inf), np.full(n, np.inf))
    U = Box(-np.ones(n), np.ones(n))
    nominal = LinearSystem(
        0.9 * np.eye(n), b * np.eye(n), everywhere, U, C=np.eye(n), initial=X, name=id
    )
    return Benchmark(
        id=id,
        catalogue_id=catalogue_id,
        title=title,
        system=StochasticSystem.from_nominal(
            nominal, GaussianNoise(std=np.ones(n)), noise_matrix=np.eye(n)
        ),
        sets={"X": everywhere, "U": U, "X0": X},
        spec=Specification(
            PROBABILISTIC,
            {"target": target, "avoid": avoid},
            formula="P=? [!avoid U<=40 target]",
            description="reach the parking spot without entering the other one before, with the "
            "largest probability",
            horizon=40,
        ),
        tags={"stochastic", "control", "stable", "python_only"},
        source=Source("vanhuijgevoort2020similarity", where, "read in arXiv v2 and v1"),
        setup={
            "nominal": nominal,
            "noise_matrix": np.eye(n),
            "X0_source": "Figs. 1, 2: the probability is given for every first state in the region",
            "region": X,
            "cells": cells,
            "input_points": [-1.0, 0.0, 1.0],
        },
        reported={"epsilon_delta": pairs},
        notes=_NOTES,
    )


def benchmark_1d() -> Benchmark:
    """The first case study of [vanhuijgevoort2020similarity]."""
    return _entry(
        "car_parking_1d",
        "P11",
        "Parking a car, 1 state, Gaussian noise",
        0.5,
        Box([-10.0], [10.0]),
        Box([4.75], [6.25]),
        Box([6.25], [10.0]),
        [200],
        [(0.05, 0.018), (0.2, 0.012), (0.5, 0.0)],
        "Sec. 6, model of eq. (7), Fig. 1",
    )


def benchmark_2d() -> Benchmark:
    """The second case study of [vanhuijgevoort2020similarity]."""
    return _entry(
        "car_parking_2d",
        "P12",
        "Parking a car, 2 states, Gaussian noise",
        0.7,
        Box([-2.0, -8.0], [10.0, 5.0]),
        Box([4.0, -4.0], [10.0, 0.0]),
        Box([4.0, 0.0], [10.0, 4.0]),
        [60, 65],
        [(0.141, 0.051), (1.005, 0.016), (1.414, 0.0)],
        "Sec. 6, model of eq. (7), Fig. 2",
    )
