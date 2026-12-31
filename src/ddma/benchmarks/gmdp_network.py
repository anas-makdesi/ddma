"""P19 ``gmdp_network_lavaei`` and P20 ``gmdp_network_lavaei_linear``: four random parts in a ring.

Source: Lavaei, Soudjani and Zamani [lavaei2021compositional], Sec. 6:

.. math::

    x_i^+ = A x_i + E \\sin(F x_i) + D w_i + B u_i + R \\varsigma_i, \\qquad y_i = C x_i, \\qquad
    \\varsigma_i \\sim N(0, 1),

with :math:`w_1 = y_3, w_2 = y_4, w_3 = y_2, w_4 = y_1`. The first network has 3 states per part,
the second (Sec. 6.1, the comparison) 5 and no sine. The inputs are not limited. The source states
no goal: it bounds the distance between the outputs of the network and of a finite model with one
state per part.
"""

import numpy as np

from ..core.geometry.sets import Box
from ..core.system.noise import GaussianNoise
from ..core.system.statespace import DiscreteTimeSystem
from ..core.system.stochastic import StochasticSystem
from ._record import Benchmark, Source, Specification
from .random_linear import PROBABILISTIC

#: which part each part listens to
LISTENS = {0: 2, 1: 3, 2: 1, 3: 0}
#: number of parts
N = 4


class _Network:
    """:math:`x^+ = \\bar A x + \\bar E \\sin(\\bar F x) + \\bar B u` on points or rows, with
    :math:`D C` in the blocks of :math:`\\bar A` that connect two parts."""

    def __init__(self, A, B, C, D, E=None, F=None, **_):
        one, wires = np.eye(N), np.zeros((N, N))
        for i, j in LISTENS.items():
            wires[i, j] = 1.0
        self.A = np.kron(one, A) + np.kron(wires, D @ C)
        self.B = np.kron(one, B)
        self.E, self.F = (None if X is None else np.kron(one, X) for X in (E, F))

    def __call__(self, x, u, w=None):
        x, u = np.asarray(x, float), np.asarray(u, float)
        out = x @ self.A.T + u @ self.B.T
        return out if self.E is None else out + np.sin(x @ self.F.T) @ self.E.T


class _Outputs:
    """:math:`(C x_1, \\dots, C x_4)` on points or rows."""

    __name__ = "part_outputs"

    def __init__(self, C):
        self.C = np.kron(np.eye(N), C)

    def __call__(self, x):
        return np.asarray(x, float) @ self.C.T


def _whole(n: int) -> Box:
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def _entry(id, catalogue_id, title, part, where, setup, reported, notes, tags) -> Benchmark:
    n, m = part["B"].shape
    C, G = part["C"], part["G"]
    X0 = Box(np.full(N * n, -1.0), np.full(N * n, 1.0))
    nominal = DiscreteTimeSystem(
        _Network(**part), _whole(N * n), _whole(N * m), output_map=_Outputs(C),
        output_space=_whole(N), initial=X0, name=id,
    )  # fmt: skip
    system = StochasticSystem.from_nominal(
        nominal, GaussianNoise(std=np.ones(N)), noise_matrix=np.kron(np.eye(N), G)
    )
    return Benchmark(
        id=id,
        catalogue_id=catalogue_id,
        title=title,
        system=system,
        sets={
            "X": system.state_space,
            "U": system.input_space,
            "X0": X0,
        },
        spec=Specification(
            PROBABILISTIC,
            {},
            description="bound the distance between the outputs of the network and of a finite "
            "model of it",
            horizon=setup["horizon"],
        ),
        tags={"stochastic", "control", "python_only", *tags},
        source=Source("lavaei2021compositional", where, "read in arXiv 1906.02930v1"),
        setup={
            "X0_source": "ddma's choice; the source states none",
            "part": part,
            "wiring": {(i, j): C for i, j in LISTENS.items()},
            **setup,
        },
        reported=reported,
        notes=(
            *notes,
            "The source states no initial states; X0 = [-1, 1]^n is ddma's choice.",
        ),
    )


def benchmark_nonlinear() -> Benchmark:
    """The network of Sec. 6: 4 parts with 3 states and a sine each."""
    part = {
        "A": np.array(
            [[0.7882, 0.3956, 0.8333], [0.7062, 0.7454, 0.9552], [0.6220, 0.3116, 0.4409]]
        ),
        "B": np.array(
            [[0.7555, 0.1557, 0.3487], [0.1271, 0.9836, 0.2030], [0.4735, 0.4363, 0.4493]]
        ),
        "G": np.array([[0.4974], [0.3339], [0.4527]]),
        "C": 0.01 * np.ones((1, 3)),
        "D": np.array([[0.074], [0.010], [0.086]]),
        "E": np.array([[0.6482], [0.6008], [0.6209]]),
        "F": np.array([[0.5146, 0.8756, 0.2461]]),
    }
    return _entry(
        "gmdp_network_lavaei",
        "P19",
        "Four nonlinear random parts in a ring, 12 states",
        part,
        "Sec. 6, eq. (6.1)",
        {
            "P": np.array([[0.5931], [0.3981], [0.5398]]),
            "small": {"A": 0.5127, "B": 2.0, "D": 0.1403, "E": 0.3, "G": 0.8386},
            "K": -np.array(
                [[0.6665, 0.3652, 0.9680], [0.4372, 0.5536, 0.5781], [0.4012, 0.1004, 0.2612]]
            ),
            "L1": -np.array([[0.6546], [0.4795], [0.2264]]),
            "radius": 1.25,
            "signal_radius": 0.05,
            "input_square": 0.25,
            "delta": 0.001,
            "beta": 0.1,
            "multiplier": 0.347,
            "horizon": 10,
        },
        {
            "Q": [-1.6568, -1.2280, 1.9276],
            "S": [0.0775, 0.0726, -0.1759],
            "L2": [-0.1713, -0.0777, -0.1044],
            "R": [1.1418, 0.5182, 0.6965],
            "C_small": 0.0371,
            "F_small": 0.7866,
            "epsilon": 6.0,
            "delta": 0.003,
            "failure": 0.04,
        },
        (
            "The printed output matrix 0.0371 of the smaller model is not C P = 0.0153, which the "
            "source's condition (5.5b) asks for.",
            "The slopes of the sine lie in [-1, 1]; the source uses [0, 1].",
        ),
        ("bounded_derivatives",),
    )


def benchmark_linear() -> Benchmark:
    """The network of Sec. 6.1: 4 parts with 5 states each, linear."""
    one = np.ones((5, 1))
    part = {"A": np.eye(5), "B": np.eye(5), "G": one, "C": 0.05 * one.T, "D": 0.1 * one}
    return _entry(
        "gmdp_network_lavaei_linear",
        "P20",
        "Four linear random parts in a ring, 20 states",
        part,
        "Sec. 6.1, unnumbered",
        {
            "P": one,
            "small": {"A": 2.0, "B": 1.0, "D": 0.2, "G": 0.97},
            "K": -0.95 * np.eye(5),
            "radius": 5.0,
            "signal_radius": 0.75,
            "input_square": 0.25,
            "delta": 0.001,
            "beta": 0.1,
            "multiplier": 0.825,
            "horizon": 5,
        },
        {
            "Q": [1.0] * 5,
            "S": [0.1] * 5,
            "R": [1.0] * 5,
            "C_small": 0.25,
            "epsilon": 20.0,
            "delta": 0.005,
            "failure": 0.03,
            "failure_two_steps": 0.8911,
        },
        ("The smaller model x+ = 2 x + ... is unstable, although the parts are not.",),
        ("linear",),
    )
