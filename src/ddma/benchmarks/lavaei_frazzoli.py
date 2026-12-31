"""C5 ``dc_motor_lavaei`` and C6 ``jet_engine_lavaei``: the two case studies of Lavaei and
Frazzoli (2023); ``jet_engine_random_lavaei``: the jet engine with random noise of Lavaei,
Soudjani, Frazzoli and Zamani (2023).

Source: [lavaei2023datadriven], Sec. 6 (read in the arXiv version 2206.09397). Both are
discrete-time systems without disturbance, to be kept in :math:`X = [-0.5, 0.5]^2` for ever.

DC motor (armature current :math:`x_1`, shaft speed :math:`x_2`), :math:`\\tau = 0.01`,
:math:`R = 1`, :math:`L = J = 0.01`, :math:`k_{dc} = 0.01`, :math:`b = 0.9`:

.. math::

    x_1^+ = x_1 + \\tau (-\\tfrac{R}{L} x_1 - \\tfrac{k_{dc}}{L} x_2 + 0.7 u_1), \\qquad
    x_2^+ = x_2 + \\tau (\\tfrac{k_{dc}}{J} x_1 - \\tfrac{b}{J} x_2 + 0.7 u_2).

With these numbers :math:`x^+ = (-0.01 x_2, 0.01 x_1 + 0.1 x_2) + 0.007 u`: nearly dead-beat,
and X is invariant under :math:`u = 0`.

Jet engine compressor (6.1), :math:`\\tau = 0.01`:

.. math::

    x_1^+ = x_1 + \\tau (-x_2 - \\tfrac32 x_1^2 - \\tfrac12 x_1^3), \\qquad
    x_2^+ = x_2 + \\tau (x_1 - u).

X is not invariant: at its left side :math:`x_1^+ < -0.5` when :math:`x_2 > -0.3125`.

With noise ([lavaei2023constructing], eq. (7.1)): :math:`0.01\\,\\varsigma` is added to both states,
:math:`\\varsigma` standard normal, and the state should stay in X for 5 steps.

The source's inputs are finite grids (spacing 0.05); the entries take the box they span as U,
so that methods with input cells apply too, and keep the spacing in ``setup``.
"""

import numpy as np

from ..core.system.noise import GaussianNoise
from ..core.system.statespace import DiscreteTimeSystem, LinearSystem
from ..core.system.stochastic import StochasticSystem
from ._record import Benchmark, Box, Source, Specification

TAU = 0.01
R, L, J, K_DC, B_F = 1.0, 0.01, 0.01, 0.01, 0.9
A_DC = np.array([[1 - TAU * R / L, -TAU * K_DC / L], [TAU * K_DC / J, 1 - TAU * B_F / J]])
B_DC = 0.7 * TAU * np.eye(2)


def jet_engine(x, u, w=None):
    """Successor of eq. (6.1) for rows of ``x`` (k, 2) and ``u`` (k, 1); no disturbance."""
    x1, x2 = x[:, 0], x[:, 1]
    return np.stack(
        [x1 + TAU * (-x2 - 1.5 * x1**2 - 0.5 * x1**3), x2 + TAU * (x1 - u[:, 0])], axis=1
    )


def _common(U, spacing, reported):
    X = Box([-0.5, -0.5], [0.5, 0.5])
    return {
        "sets": {"X": X, "U": U, "X_data": X, "U_data": U},
        "spec": Specification("safety", {"safe": X}, description="stay in [-0.5, 0.5]^2"),
        "setup": {"input_spacing": spacing, "delta": 0.05, "beta": 0.01},
        "reported": reported,
        "status": "partial",
    }


NOTE = (
    "The certificate printed in the source fails the source's own conditions and its relation "
    "is empty (reproductions/lcss2023_lavaei.py), so the reported numbers are not results to match."
)
INPUTS = "U is the box spanned by the source's finite input grid (spacing 0.05)."


def benchmark_dc_motor() -> Benchmark:
    """The DC motor of [lavaei2023datadriven], Sec. 6."""
    U = Box([-0.3, -0.3], [0.3, 0.3])
    X = Box([-0.5, -0.5], [0.5, 0.5])
    return Benchmark(
        id="dc_motor_lavaei",
        catalogue_id="C5",
        title="DC motor, discrete time (Lavaei and Frazzoli 2023)",
        system=LinearSystem(
            A_DC, B_DC, state_space=X, input_space=U, state_names=("i", "omega"),
            input_names=("u1", "u2"), name="DC motor (discrete time)",
        ),
        tags={"linear", "deterministic"},
        source=Source("lavaei2023datadriven", "Sec. 6 (unnumbered dynamics)", "arXiv 2206.09397"),
        notes=(NOTE, INPUTS, "X is invariant under u = 0."),
        **_common(U, 0.05, {"N": 156052, "eps": 0.37}),
    )  # fmt: skip


def benchmark_jet_engine() -> Benchmark:
    """The jet engine compressor of [lavaei2023datadriven], Sec. 6, eq. (6.1)."""
    U = Box([-0.5], [0.5])
    X = Box([-0.5, -0.5], [0.5, 0.5])
    return Benchmark(
        id="jet_engine_lavaei",
        catalogue_id="C6",
        title="Jet engine compressor, discrete time (Lavaei and Frazzoli 2023)",
        system=DiscreteTimeSystem(
            jet_engine, X, U, state_names=("x1", "x2"), input_names=("u",),
            name="jet engine compressor",
        ),
        tags={"nonlinear", "polynomial", "deterministic", "bounded_derivatives"},
        source=Source("lavaei2023datadriven", "Sec. 6, eq. (6.1)", "arXiv 2206.09397"),
        notes=(NOTE, INPUTS),
        **_common(U, 0.05, {"N": 1100794, "eps": 0.35}),
    )  # fmt: skip


def benchmark_jet_engine_random() -> Benchmark:
    """The jet engine with random noise of [lavaei2023constructing], Sec. 7, eq. (7.1)."""
    from .random_linear import PROBABILISTIC

    U = Box([-0.5], [0.5])
    X = Box([-0.5, -0.5], [0.5, 0.5])
    nominal = benchmark_jet_engine().system
    return Benchmark(
        id="jet_engine_random_lavaei",
        catalogue_id="C6",
        title="Jet engine compressor with random noise (Lavaei et al. 2023)",
        system=StochasticSystem.from_nominal(nominal, GaussianNoise(0.0, std=[0.01, 0.01])),
        sets={"X": X, "U": U, "X_data": X, "U_data": U},
        spec=Specification(
            PROBABILISTIC,
            {"safe": X},
            formula="P>=0.90 [G<=5 safe]",
            description="stay in [-0.5, 0.5]^2 for 5 steps from (-0.3, 0.3), with the largest "
            "guaranteed probability",
        ),
        tags={"nonlinear", "polynomial", "stochastic", "synthesis", "python_only"},
        source=Source("lavaei2023constructing", "Sec. 7, eq. (7.1)", "arXiv 2206.14402"),
        setup={"input_spacing": 0.05, "eta": 0.05, "beta": 0.01, "start": (-0.3, 0.3), "steps": 5},
        reported={"N": 553559, "M": 783, "eps": 0.7, "probability": 0.9, "confidence": 0.98},
        notes=(
            "The printed function gives a bound above 1 on the probability of a gap, and the gap "
            "0.7 is larger than the distance of any state to the border of X "
            "(reproductions/lcss2023_lavaei_random.py), so the reported numbers are not results "
            "to match.",
            INPUTS,
        ),
        status="partial",
    )
