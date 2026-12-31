"""P3 ``gene_regulation_soudjani``: gene expression with noise that grows with the state.

Source: Soudjani and Abate [soudjani2013adaptive], Sec. 6.2, eq. (6.2) and Table 6.1. The
state holds the concentrations (nM) of the active gene, the mRNA and the protein:

.. math::

    x_1^+ &= (1 - 2 k_d \\Delta) x_1 + 2 k_d \\Delta D^*_{ss}
             + \\sqrt{2 k_d \\Delta D^*_{ss}}\\, \\varsigma_1, \\\\
    x_2^+ &= k_r \\Delta x_1 + (1 - \\gamma_r \\Delta) x_2
             + \\sqrt{k_r \\Delta x_1 + \\gamma_r \\Delta x_2}\\, \\varsigma_2, \\\\
    x_3^+ &= k_p \\Delta x_2 + (1 - \\gamma_p \\Delta) x_3
             + \\sqrt{k_p \\Delta x_2 + \\gamma_p \\Delta x_3}\\, \\varsigma_3,

with independent standard normal :math:`\\varsigma_i`. The question is the probability of
staying within 10 % of the steady state for a number of steps. The source does not print the
sampling interval :math:`\\Delta`; its numbers :math:`l_1, l_2, p_1` in Sec. 6.2.2 give 1 s.

:func:`switching_system` is the version of Sec. 6.2.2 with two random modes: the concentration
:math:`x_1` of the active gene is replaced by one of two values, :math:`l_1` or :math:`l_2`.
"""

import numpy as np

from ..core.finite_model.finite_stochastic import MarkovTransitions
from ..core.finite_model.random_modes import JumpSystem
from ..core.geometry.sets import Box
from ..core.system.noise import GaussianNoise
from ..core.system.statespace import DiscreteTimeSystem
from ..core.system.stochastic import StochasticSystem
from ._record import Benchmark, Source, Specification
from .random_linear import PROBABILISTIC

K_D, K_R, GAMMA_R, GAMMA_P = 0.001, 0.0078, 0.0039, 0.0007  # 1/s, Table 6.1
K_P = 11 * GAMMA_R
DT = 1.0  # not printed in the source; follows from l1, l2, p1 of its Sec. 6.2.2
P_SS = 65.0
M_SS = GAMMA_P / K_P * P_SS
D_SS = GAMMA_R / K_R * M_SS
STEADY = np.array([D_SS, M_SS, P_SS])
SAFE = Box(0.9 * STEADY, 1.1 * STEADY)
#: Sec. 6.2.2: the two values of the active gene, and the chances (rows: now, columns: next)
LEVELS = (0.4295, 0.6311)
SWITCHING = ((0.9990, 0.0010), (0.0010, 0.9990))


def noise_free(x, u, w):
    """The mean of eq. (6.2)."""
    x1, x2, x3 = x.T
    return np.stack(
        [
            (1 - 2 * K_D * DT) * x1 + 2 * K_D * DT * D_SS,
            K_R * DT * x1 + (1 - GAMMA_R * DT) * x2,
            K_P * DT * x2 + (1 - GAMMA_P * DT) * x3,
        ],
        axis=1,
    )


def noise_size(x, u, w):
    """The standard deviations of eq. (6.2); NaN outside the concentrations they are defined
    for, which :class:`~ddma.core.AffineNoise` refuses."""
    x1, x2, x3 = x.T
    v = np.stack(
        [
            np.full(x1.shape, 2 * K_D * DT * D_SS),
            K_R * DT * x1 + GAMMA_R * DT * x2,
            K_P * DT * x2 + GAMMA_P * DT * x3,
        ],
        axis=1,
    )
    with np.errstate(invalid="ignore"):
        return np.sqrt(v)


def noise_free_box(x_lo, x_hi, u_lo, u_hi):
    """The mean increases in every state [elementary]."""
    return noise_free(x_lo, u_lo, None), noise_free(x_hi, u_hi, None)


def noise_size_box(x_lo, x_hi, u_lo, u_hi):
    """The standard deviations increase in every state [elementary]."""
    return noise_size(x_lo, u_lo, None), noise_size(x_hi, u_hi, None)


def _mode(level: float) -> StochasticSystem:
    """mRNA and protein while the active gene has the concentration ``level``."""
    safe = Box(SAFE.lo[1:], SAFE.hi[1:])

    def with_level(function):
        def part(x, u, w):
            return function(np.column_stack([np.full(len(x), level), x]), u, w)[:, 1:]

        return part

    mean, size = with_level(noise_free), with_level(noise_size)
    nominal = DiscreteTimeSystem(mean, safe, Box([], []), state_names=("M", "P"))
    return StochasticSystem.from_nominal(
        nominal,
        GaussianNoise(0.0, std=np.ones(2)),
        scale=size,
        nominal_box=lambda a, b, u, v: (mean(a, u, None), mean(b, v, None)),
        scale_box=lambda a, b, u, v: (size(a, u, None), size(b, v, None)),
    )


def switching_system() -> JumpSystem:
    """The model of [soudjani2013adaptive], Sec. 6.2.2: the state is the mode (the concentration of
    the active gene is ``LEVELS[z]``) with the concentrations of mRNA and protein. The mode is drawn
    anew at every step with the chances ``SWITCHING``. The safe set is the same in both modes."""
    chances = MarkovTransitions.from_dense(np.array(SWITCHING)[:, None, :])
    return JumpSystem([_mode(v) for v in LEVELS], chances, modes=("q1", "q2"))


def benchmark() -> Benchmark:
    """The global stochastic approximation of [soudjani2013adaptive], Sec. 6.2.1."""
    nominal = DiscreteTimeSystem(
        noise_free,
        SAFE,
        Box([], []),
        state_names=("D_active", "M", "P"),
        name="gene regulation",
    )
    return Benchmark(
        id="gene_regulation_soudjani",
        catalogue_id="P3",
        title="Gene regulation with noise that grows with the state",
        system=StochasticSystem.from_nominal(
            nominal,
            GaussianNoise(0.0, std=np.ones(3)),
            scale=noise_size,
            nominal_box=noise_free_box,
            scale_box=noise_size_box,
        ),
        sets={"X": SAFE, "U": nominal.input_space},
        spec=Specification(
            PROBABILISTIC,
            {"safe": SAFE},
            formula="P=? [G<=10 safe]",
            description="the probability of staying within 10 % of the steady state",
            horizon=10,
        ),
        tags={"stochastic", "state_dependent_noise", "monotone", "verification", "python_only"},
        source=Source(
            "soudjani2013adaptive",
            "Sec. 6.2, eq. (6.2), Table 6.1",
            "read in the authors' copy of the paper",
        ),
        setup={
            "parameters": {
                "k_a": K_D,
                "k_d": K_D,
                "k_r": K_R,
                "gamma_r": GAMMA_R,
                "k_p": K_P,
                "gamma_p": GAMMA_P,
                "delta": DT,
            },
        },
        reported={"steady_state": (0.5303, 1.0606, 65.0)},
        status="partial",
        notes=(
            "The source does not print the sampling interval; its numbers l1, l2, p1 in Sec. 6.2.2 "
            "give 1 s (reproductions/siads2013_soudjani.py, which also compares its errors).",
            "The source's states are all nonnegative concentrations; X is the box in which "
            "the process has to stay, the part the source grids.",
            "Sec. 6.2.2 also treats a version whose gene switches between two modes at random: "
            "ddma.benchmarks.gene_regulation.switching_system().",
        ),
    )
