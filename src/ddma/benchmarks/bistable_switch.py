"""P2 ``bistable_switch_dutreix``: a nonlinear monotone switch with cut-off Gaussian noise.

Source: Dutreix and Coogan [dutreix2021specification], Sec. VII, eq. (17) (read in arXiv
1903.02191v2):

.. math::

    x_1^+ &= x_1 + (-a x_1 + x_2) \\Delta T + \\varsigma_1, \\\\
    x_2^+ &= x_2 + \\Bigl(\\frac{x_1^2}{x_1^2 + 1} - b x_2\\Bigr) \\Delta T + \\varsigma_2,

with :math:`a = 1.3`, :math:`b = 0.25`, :math:`\\Delta T = 0.05` and independent
:math:`\\varsigma_i`, Gaussian with mean -0.3 and variance 0.1, cut off to
:math:`[-0.4, -0.2]`. A state that the noise would push out of the domain :math:`D` stays on
its boundary (ddma: coordinate by coordinate). :math:`D = [0, 4]^2` and the
labelled cells are printed only in Figs. 6 and 7.
"""

import numpy as np

from ..core.noise import GaussianNoise
from ..core.sets import Box
from ..core.statespace import DiscreteTimeSystem
from ..core.stochastic import StochasticSystem
from ._record import Benchmark, Source, Specification
from .random_linear import PROBABILISTIC

A, B, DT = 1.3, 0.25, 0.05
MEAN, VARIANCE = -0.3, 0.1  # before the cut-off
D = Box([0.0, 0.0], [4.0, 4.0])
CUT_OFF = Box([-0.4, -0.4], [-0.2, -0.2])
#: the cells labelled A in Fig. 6 (specification 1)
A_CELLS = {
    "A1": Box([1, 1], [2, 2]),
    "A2": Box([2, 1], [3, 2]),
    "A3": Box([2, 2], [3, 3]),
}


def noise_free(x, u, w):
    """The right-hand side of eq. (17) without the noise."""
    x1, x2 = x[:, 0], x[:, 1]
    q = x1**2
    return np.stack([x1 + (-A * x1 + x2) * DT, x2 + (q / (q + 1) - B * x2) * DT], axis=1)


def noise_free_box(x_lo, x_hi, u_lo, u_hi):
    """The successors of a cell without the noise: on :math:`x \\ge 0` the map increases in
    both states, so the box is spanned by the images of the two corners [elementary]."""
    if np.any(np.asarray(x_lo) < 0):
        raise ValueError("eq. (17) is increasing for x >= 0 only")
    return noise_free(x_lo, u_lo, None), noise_free(x_hi, u_hi, None)


def benchmark() -> Benchmark:
    """The case study of [dutreix2021specification]."""
    nominal = DiscreteTimeSystem(
        noise_free, D, Box([], []), state_names=("x1", "x2"), name="bistable switch"
    )
    noise = GaussianNoise(MEAN, std=np.full(2, np.sqrt(VARIANCE)), support=CUT_OFF)
    return Benchmark(
        id="bistable_switch_dutreix",
        catalogue_id="P2",
        title="Nonlinear monotone switch with cut-off Gaussian noise",
        system=StochasticSystem.from_nominal(nominal, noise, nominal_box=noise_free_box, clip_to=D),
        sets={"X": D, "U": nominal.input_space},
        spec=Specification(
            PROBABILISTIC,
            A_CELLS,
            formula="P>=0.80 [G ((!A & X A) -> (X X A & X X X A))]",
            description="the source's specification 1 (A is the union of A1 to A3): whoever "
            "enters A stays there for at least two more steps",
        ),
        tags={"stochastic", "nonlinear", "monotone", "verification", "python_only"},
        source=Source(
            "dutreix2021specification",
            "Sec. VII, eq. (17), Fig. 6",
            "read in arXiv 1903.02191v2",
        ),
        setup={
            "parameters": {"a": A, "b": B, "dT": DT},
            "partition": (4, 4),
            "stop_spec1": 0.13,
            "stop_spec2": 0.1,
        },
        reported={
            "states_spec1": 3531,
            "refinements_spec1": 12,
            "states_spec2": 4845,
            "refinements_spec2": 13,
        },
        notes=(
            "Specification 2, P<=0.90 [(F G A -> F B) & (F C -> G !B)], uses other cells: A "
            "[0,1]x[0,1]; B [0,1]x[3,4], [1,2]x[1,2], [3,4]x[1,2], [3,4]x[0,1]; C [2,3]x[3,4] "
            "(Fig. 7).",
            "With the printed noise (mean -0.3) x2 falls by at least 0.15 per step until it "
            "reaches 0: the noise-free part raises it by at most 0.05.",
            "The numbers of states and refinements are those of the source's refinement "
            "algorithm, which ddma does not implement yet.",
        ),
    )
