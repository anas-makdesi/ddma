"""P4 ``office_building_haesaert`` and P5 ``two_zone_heating_haesaert``: heated buildings with
Gaussian noise.

Source: Haesaert, Soudjani and Abate [haesaert2017verification], Secs. 5.2 and 5.3. Both are

.. math::

    x^+ = A x + B u + G \\varsigma, \\qquad y = C x, \\qquad \\varsigma \\sim N(0, I)

(source notation :math:`F, e` or :math:`B_w, w` for :math:`G, \\varsigma`), with unlimited inputs.

- P4: air temperature of an office around its nominal value, 5 states, 1 input, 5 minutes per step;
  the source controls it through one of four smaller models (:data:`REDUCED`);
- P5: two heated zones and the outside temperature, 3 states, 2 inputs.
"""

import numpy as np

from ..core.noise import GaussianNoise
from ..core.sets import Box
from ..core.statespace import LinearSystem
from ..core.stochastic import StochasticSystem
from ._record import Benchmark, Source, Specification
from .random_linear import PROBABILISTIC


def _whole(n: int) -> Box:
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


# ---------------------------------------------------------------- P4, Sec. 5.3

A = np.array(
    [
        [0.4487, 0.216, 0.2164, 0.1186, 2.96e-4],
        [0.216, 0.1778, 0.3719, 0.2334, 8.789e-4],
        [0.09639, 0.1657, 0.6569, 0.08082, 1.928e-4],
        [0.005234, 0.0103, 8.007e-3, 0.9708, 0.005667],
        [0.0, 0.0, 0.0, 0.0, 0.7788],
    ]
)
B = np.array([[0.1326], [0.3725], [1.029], [4.309e-3], [0.0]])
G = np.array(
    [
        [0.006918, 0.06596, 0.0],
        [0.01372, 0.1308, 0.0],
        [0.004712, 0.04492, 0.0],
        [2.485e-4, 0.002369, 0.0],
        [0.0, 0.0, 0.6273],
    ]
)
C = np.array([[0.0, 1.0, 0.0, 0.0, 0.0]])
#: |u_s| of the smaller models; c_1 = 0.04 is not printed, it is what Table 1 needs
INPUT_BOUND = 0.2

#: App. A of the source: the smaller models M1 to M4 and their relations (numbers as printed)
REDUCED = {
    "M1": {
        "A": [[0, -0.8572], [1, 1.857]],
        "B": [[-0.5343], [0.5523]],
        "G": [[-5.916e-3, -0.0564, 8.62e-3], [6.138e-3, 0.05852, -6.739e-3]],
        "C": [[0, 1]],
        "R": [[1.403]],
        "Q": [[-0.08954, -0.07712]],
        "K": [[-0.5717, -0.4705, -0.9859, -0.6213, -0.002364]],
        "P": [[-1.061, 0.09045], [0, 1], [-2.295, -0.9696], [9.064, 8.775], [0, 0]],
        "M": [
            [0.4797, 0.1476, 0.3298, 0.1397, -0.001306],
            [0.1476, 1.104, 0.1592, 0.06704, -0.00359],
            [0.3298, 0.1592, 0.2862, 0.1207, -0.001327],
            [0.1397, 0.06704, 0.1207, 0.1744, 0.003174],
            [-0.001306, -0.00359, -0.001327, 0.003174, 0.003676],
        ],
    },
    "M2": {
        "A": [[0, -0.05267], [0.125, -0.1081]],
        "B": [[0.8917], [0.3725]],
        "G": [[0.01925, 0.1835, 0.002356], [0.01372, 0.1308, 3.229e-5]],
        "C": [[0, 1]],
        "R": [[1.004]],
        "Q": [[-1.857, 1.406]],
        "K": [[-0.3553, -0.2931, -0.65, -0.4739, -0.002547]],
        "P": [[-0.6186, 0.2348], [0, 1], [2.562, -2.314], [-0.009378, 0.001329], [0, 0]],
        "M": [
            [0.2416, 0.06342, 0.3159, 0.1299, 0.00106],
            [0.06342, 1.772, 0.07267, 0.02663, 0.0007664],
            [0.3159, 0.07267, 0.4191, 0.1728, 0.001395],
            [0.1299, 0.02663, 0.1728, 0.08168, 0.000351],
            [0.00106, 0.0007664, 0.001395, 0.000351, 0.0001456],
        ],
    },
    "M3": {
        "A": [[0.9951]],
        "B": [[0.1194]],
        "G": [[0.001497, 0.01427, 0.01467]],
        "C": [[1]],
        "R": [[0.3074]],
        "Q": [[-0.0008755]],
        "K": [[-0.5796, -0.477, -0.9978, -0.6265, -0.00236]],
        "P": [[1.004], [1], [1.006], [0.9713], [0]],
        "M": [
            [8.584, -4.974, 4.929, 2.078, 0.1158],
            [-4.974, 3.944, -3.106, -1.31, -0.05919],
            [4.929, -3.106, 3.917, 1.653, 0.06135],
            [2.078, -1.31, 1.653, 0.7024, 0.02595],
            [0.1158, -0.05919, 0.06135, 0.02595, 0.01179],
        ],
    },
    "M4": {
        "A": [[0.1203]],
        "B": [[0.3829]],
        "G": [[0.01257, 0.1198, 0.0002907]],
        "C": [[1]],
        "R": [[0.8996]],
        "Q": [[-0.6961]],
        "K": [[-0.5307, -0.4366, -0.9241, -0.5946, -0.002391]],
        "P": [[-1.191], [1], [1.242], [-0.01296], [0]],
        "M": [
            [0.03949, -0.01465, 0.06076, 0.02542, 1.999e-5],
            [-0.01465, 1.788, 0.1162, 0.05143, -0.0005164],
            [0.06076, 0.1162, 0.128, 0.05469, -2.765e-5],
            [0.02542, 0.05143, 0.05469, 0.04108, -0.0004062],
            [1.999e-5, -0.0005164, -2.765e-5, -0.0004062, 0.0003725],
        ],
    },
}


def _source(where: str) -> Source:
    return Source("haesaert2017verification", where, "read in the published paper")


def benchmark_office() -> Benchmark:
    """The second case study of [haesaert2017verification]."""
    inf = np.inf
    safe = Box([-inf, -0.5, -inf, -inf, -inf], [inf, 0.5, inf, inf, inf])
    start = Box(np.zeros(5), np.zeros(5))
    nominal = LinearSystem(
        A, B, _whole(5), _whole(1), C=C, output_space=_whole(1), initial=start, name="office"
    )
    return Benchmark(
        id="office_building_haesaert",
        catalogue_id="P4",
        title="Office building, 5 states, Gaussian noise",
        system=StochasticSystem.from_nominal(
            nominal, GaussianNoise(std=np.ones(3)), noise_matrix=G
        ),
        sets={"X": nominal.state_space, "U": nominal.input_space, "X0": start},
        spec=Specification(
            PROBABILISTIC,
            {"safe": safe},
            formula="P>=p [G<=6 safe]",
            description="keep the air temperature within 0.5 degrees of its nominal value for "
            "6 steps (30 minutes) with the largest probability",
            horizon=6,
        ),
        tags={"stochastic", "control", "stable", "reduced_model", "python_only"},
        source=_source("Sec. 5.3 (unnumbered equations), App. A, Table 1"),
        setup={
            "X0_source": "the origin (Sec. 5.3)",
            "nominal": nominal,
            "noise_matrix": G,
            "reduced_models": REDUCED,
            "abstract_input_bound": INPUT_BOUND,
            "epsilon": 0.2014,
            "delta": 0.01,
        },
        reported={
            "guaranteed_from_origin": 0.6844,
            "guaranteed_from_edge": 0.6704,
            "simulated_from_origin": 0.999,
            "simulated_from_edge": 0.9987,
        },
        notes=(
            "The bound c_1 on the squared input of the smaller models is not printed; "
            "c_1 = 0.04 reproduces Table 1.",
            "The first two columns of the noise matrix are proportional up to the printed digits.",
        ),
    )


# ---------------------------------------------------------------- P5, Sec. 5.2

A_ZONES = np.array([[0.8725, 0.0625, 0.0375], [0.0625, 0.8775, 0.0250], [0.0, 0.0, 0.9900]])
#: the source prints 0.60 for the second zone
B_ZONES = np.array([[0.0650, 0.0], [0.0, 0.0600], [0.0, 0.0]])
G_ZONES = np.array([[0.05, -0.02, 0.0], [-0.02, 0.05, 0.0], [0.0, 0.0, 0.1]])
C_ZONES = np.eye(2, 3)
X0_ZONES = np.array([16.0, 14.0, -5.0])
TARGET = Box([20.5, 20.5], [21.0, 21.0])


def benchmark_zones() -> Benchmark:
    """The first case study of [haesaert2017verification]."""
    inf = np.inf
    start = Box(X0_ZONES, X0_ZONES)
    nominal = LinearSystem(
        A_ZONES,
        B_ZONES,
        _whole(3),
        _whole(2),
        C=C_ZONES,
        output_space=_whole(2),
        initial=start,
        name="two zones",
    )
    return Benchmark(
        id="two_zone_heating_haesaert",
        catalogue_id="P5",
        title="Two heated zones and the outside temperature, Gaussian noise",
        system=StochasticSystem.from_nominal(
            nominal, GaussianNoise(std=np.ones(3)), noise_matrix=G_ZONES
        ),
        sets={"X": nominal.state_space, "U": nominal.input_space, "X0": start},
        spec=Specification(
            PROBABILISTIC,
            {"target": Box([*TARGET.lo, -inf], [*TARGET.hi, inf])},
            formula="P=? [F G target]",
            description="bring both zones into [20.5, 21] degrees and keep them there; the source "
            "simulates 200 steps",
            horizon=200,
        ),
        tags={"stochastic", "control", "stable", "python_only"},
        source=_source("Sec. 5.2, eq. (2)"),
        setup={
            "X0_source": "x(0) in Sec. 5.2",
            "nominal": nominal,
            "noise_matrix": G_ZONES,
            "epsilon": 0.16,
            "abstract_inputs": Box([10.0, 10.0], [30.0, 30.0]),
        },
        reported={"delta": 0.073, "separations_in_200_steps": 4},
        notes=(
            "The source prints 0.60 for the heating gain of the second zone; ddma takes 0.060. "
            "With it the rows of the two zones (without the outside temperature) sum to 1, and "
            "the input that holds 20.75 degrees lies in the source's range [10, 30]; with 0.60 it "
            "would be 2.1.",
            "The text starts zone 2 at 14 degrees, Fig. 3 at 15.",
        ),
    )
