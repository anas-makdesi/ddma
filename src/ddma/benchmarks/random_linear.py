"""P1 ``random_linear_lahijanian``: a planar linear system with cut-off Gaussian noise.

Source: Lahijanian, Andersson and Belta [lahijanian2015formal], Sec. VIII-A (Case Study 1,
verification; the equations are not numbered):

.. math::

    x^+ = A_1 x + \\varsigma, \\qquad A_1 = \\begin{bmatrix} 0.4 & 0.1 \\\\ 0 & 0.5 \\end{bmatrix},

on the square :math:`[-2, 2]^2`, where :math:`\\varsigma` is Gaussian with mean 0 and
covariance :math:`0.091 I`, cut off to :math:`[-0.4, 0.4]^2`. The lines
:math:`x_i \\in \\{-1, 0, 1\\}` split the square into 16 cells; the positions of the obstacle
and destination cells are printed only in Fig. 4(a). There is no input and no worst-case
disturbance.
"""

import numpy as np

from ..core.noise import GaussianNoise
from ..core.sets import Box
from ..core.statespace import LinearSystem
from ..core.stochastic import StochasticSystem
from ._record import Benchmark, Source, Specification, register_spec_kind

PROBABILISTIC = register_spec_kind(
    "probabilistic",
    "the formula bounds the probability of a temporal property over the named sets "
    "(random systems)",
)

A1 = np.array([[0.4, 0.1], [0.0, 0.5]])
VARIANCE = 0.091  # before the cut-off
X = Box([-2.0, -2.0], [2.0, 2.0])
W = Box([-0.4, -0.4], [0.4, 0.4])
#: Fig. 4(a) of the source
OBSTACLES = {
    "obs1": Box([-2, -2], [-1, -1]),
    "obs2": Box([0, -1], [1, 0]),
    "obs3": Box([-1, 0], [0, 1]),
    "obs4": Box([1, 1], [2, 2]),
}
DESTINATIONS = {"des1": Box([-1, -1], [0, 0]), "des2": Box([0, 0], [1, 1])}


def benchmark() -> Benchmark:
    """Case Study 1 of [lahijanian2015formal]."""
    nominal = LinearSystem(A1, None, X, Box([], []), state_names=("x1", "x2"), name="linear")
    noise = GaussianNoise(0.0, std=np.full(2, np.sqrt(VARIANCE)), support=W)
    return Benchmark(
        id="random_linear_lahijanian",
        catalogue_id="P1",
        title="Planar linear system with cut-off Gaussian noise",
        system=StochasticSystem.from_nominal(nominal, noise),
        sets={"X": X, "U": nominal.input_space},
        spec=Specification(
            PROBABILISTIC,
            {**OBSTACLES, **DESTINATIONS},
            formula="P<0.05 [X obs]",
            description="the source's specification 1 (obs is the union of obs1 to obs4); "
            "specification 2 is P>=0.90 [!obs U des], specification 3 is "
            "P>=0.90 [(!obs & P<0.05 [X obs]) U des]",
        ),
        tags={"stochastic", "verification", "stable", "python_only"},
        source=Source(
            "lahijanian2015formal",
            "Sec. VIII-A (unnumbered equations), Fig. 4(a)",
            "read in the published paper",
        ),
        setup={"partition": (4, 4), "size_limit": 0.05},
        reported={
            "states_spec1": 310,
            "refinements_spec1": 88,
            "states_spec2": 1163,
            "refinements_spec2": 371,
            "covariance_after_cut_off": 0.041,
        },
        notes=(
            "The source gives the covariance after the cut-off as 0.041; the printed law has "
            "0.042 (tests/test_stochastic.py).",
            "The numbers of states and refinements are those of the source's refinement "
            "algorithm, which ddma does not implement yet.",
            "Case Study 2 (Sec. VIII-B) switches between this matrix and two others, with "
            "noise uniform on the same square.",
        ),
    )
