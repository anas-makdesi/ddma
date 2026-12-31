"""P1 ``random_linear_lahijanian`` and ``random_switched_lahijanian``: planar linear systems with
bounded noise.

Source: Lahijanian, Andersson and Belta [lahijanian2015formal], Sec. VIII-A (Case Study 1,
verification; the equations are not numbered):

.. math::

    x^+ = A_1 x + \\varsigma, \\qquad A_1 = \\begin{bmatrix} 0.4 & 0.1 \\\\ 0 & 0.5 \\end{bmatrix},

on the square :math:`[-2, 2]^2`, where :math:`\\varsigma` is Gaussian with mean 0 and
covariance :math:`0.091 I`, cut off to :math:`[-0.4, 0.4]^2`. The lines
:math:`x_i \\in \\{-1, 0, 1\\}` split the square into 16 cells; the positions of the obstacle
and destination cells are printed only in Fig. 4(a). There is no input and no worst-case
disturbance.

``random_switched_lahijanian`` is Case Study 2 (Sec. VIII-B, synthesis): the controller picks one of
the matrices :math:`A_1`, :math:`A_2`, :math:`A_3` at each step, and the noise is uniform on the
same square.
"""

import numpy as np

from ..core.geometry.sets import Box, FiniteSet
from ..core.system.noise import GaussianNoise, UniformNoise
from ..core.system.statespace import DiscreteTimeSystem, LinearSystem
from ..core.system.stochastic import StochasticSystem
from ._record import Benchmark, Source, Specification, register_spec_kind

PROBABILISTIC = register_spec_kind(
    "probabilistic",
    "the formula bounds the probability of a temporal property over the named sets "
    "(random systems)",
)

A1 = np.array([[0.4, 0.1], [0.0, 0.5]])
#: the matrices of Case Study 2; the input 1, 2 or 3 picks one
MODES = np.array([A1, [[0.4, 0.5], [0.0, 0.5]], [[0.4, 0.0], [0.5, 0.5]]])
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
            "algorithm, which cuts polytopes; ddma splits boxes (ddma.methods.formula_refinement).",
        ),
    )


def _switched(x, u, w):
    """:math:`A_u x` for rows of states and modes."""
    A = MODES[np.asarray(u)[:, 0].astype(int) - 1]
    return np.einsum("kij,kj->ki", A, x)


def _switched_box(x_lo, x_hi, u_lo, u_hi):
    """Smallest box around :math:`A_m x` over a box of states, for one mode per row."""
    if np.any(u_lo != u_hi):
        raise ValueError("the box of the successors needs one mode per row")
    A = MODES[u_lo[:, 0].astype(int) - 1]
    centre, radius = 0.5 * (x_lo + x_hi), 0.5 * (x_hi - x_lo)
    m, r = np.einsum("kij,kj->ki", A, centre), np.einsum("kij,kj->ki", np.abs(A), radius)
    return m - r, m + r


def benchmark_switched() -> Benchmark:
    """Case Study 2 of [lahijanian2015formal]."""
    nominal = DiscreteTimeSystem(
        _switched, X, FiniteSet([[1.0], [2.0], [3.0]]),
        name="switched linear", state_names=("x1", "x2"), input_names=("mode",),
    )  # fmt: skip
    noise = UniformNoise(W)
    return Benchmark(
        id="random_switched_lahijanian",
        catalogue_id="P1",
        title="Planar switched linear system with uniform noise",
        system=StochasticSystem.from_nominal(nominal, noise, nominal_box=_switched_box),
        sets={"X": X, "U": nominal.input_space},
        spec=Specification(
            PROBABILISTIC,
            {**OBSTACLES, **DESTINATIONS},
            formula="P>=0.90 [!obs U des]",
            description="the source's specification 2, with the largest guaranteed probability",
        ),
        tags={"stochastic", "synthesis", "switched", "python_only"},
        source=Source(
            "lahijanian2015formal",
            "Sec. VIII-B (unnumbered equations), Fig. 4(a)",
            "read in the published paper",
        ),
        setup={"partition": (4, 4), "size_limit": 0.05},
        reported={"states": 4489, "refinements": 609},
        notes=(
            "The square is not invariant: modes 2 and 3 can lead out of it (from (2, 2) to x1 = "
            "2.2 and x2 = 2.4 with the largest noise). The source assumes that the state stays "
            "inside (eq. (1)) and does not say what happens otherwise.",
        ),
    )
