"""A7 ``scalar_maps``: static set-valued maps for over-approximation benchmarks.

Two entries, both maps :math:`F : [-\\pi, \\pi]^2 \\rightrightarrows \\mathbb{R}` with
:math:`w \\in [-0.1, 0.1]` and no control specification (timing and conservatism only):

- ``scalar_map_tac``: :math:`F(z) = 2(\\sin z_1 + \\sin z_2 + z_1 + z_2) + w`, monotone;
  TAC 2024 [makdesi2024datadriven], Section V-A, eq. (37).
  Reproduction: ``reproductions/tac_overapproximation.py``.
- ``scalar_map_thesis``: :math:`F(z) = \\cos z_1 + 0.5 \\cos z_2 + w`, bounded derivatives,
  not monotone; thesis [makdesi2023thesis], Section 3.4, eq. (3.36).
  Reproduction: ``reproductions/thesis_ch3.py``.
"""

import numpy as np

from ..core.system.maps import SetValuedMap
from ._record import Benchmark, Box, Source, Specification

LO, HI, W_BOUND = -np.pi, np.pi, 0.1


def f_tac(z, w):
    """Eq. (37) of TAC 2024 at the regressors ``z`` (K, 2), plus ``w`` (K, 1)."""
    return (2 * (np.sin(z[:, 0]) + np.sin(z[:, 1]) + z[:, 0] + z[:, 1]))[:, None] + w


def f_thesis(z, w):
    """Eq. (3.36) of the thesis at the regressors ``z`` (K, 2), plus ``w`` (K, 1)."""
    return (np.cos(z[:, 0]) + 0.5 * np.cos(z[:, 1]))[:, None] + w


def _map(f):
    return SetValuedMap(
        f,
        Box([LO, LO], [HI, HI]),
        n_r=1,
        disturbance=Box([-W_BOUND], [W_BOUND]),
        input_names=("z1", "z2"),
        disturbance_names=("w",),
    )


def _common():
    return {
        "sets": {},
        "spec": Specification("none", description="over-approximation of F (criterion mu)"),
    }


def benchmark_tac() -> Benchmark:
    """The monotone map of TAC 2024, eq. (37)."""
    return Benchmark(
        id="scalar_map_tac",
        catalogue_id="A7",
        title="Monotone scalar map (TAC 2024)",
        system=_map(f_tac),
        tags={"monotone", "map", "bounded_noise"},
        source=Source("makdesi2024datadriven", "Section V-A, eq. (37)"),
        setup={
            "data_law": "uniform",
            "figure_8": {"n_data": 10**6, "K": (30, 30), "c": 0.01},
            "experiment_partition_size": {"n_data": 10**6, "c": 0.01},
            "signs": (1, 1),
        },
        reported={},
        status="verified",
        notes=("The paper reports its results as figures (Figs. 8-10) only.",),
        **_common(),
    )


def benchmark_thesis() -> Benchmark:
    """The bounded-derivative map of the thesis, eq. (3.36)."""
    return Benchmark(
        id="scalar_map_thesis",
        catalogue_id="A7",
        title="Bounded-derivative scalar map (thesis)",
        system=_map(f_thesis),
        tags={"bounded_derivatives", "map", "bounded_noise"},
        source=Source("makdesi2023thesis", "Section 3.4, eq. (3.36)"),
        setup={
            "data_law": "uniform",
            "figure_3_5": {"n_data": 10**7, "K": (50, 50), "c": 0.01},
            "J_lo": (-1.0, -0.5),
            "J_hi": (1.0, 0.5),
        },
        reported={},
        status="verified",
        notes=(
            "The Jacobian bounds J_lo, J_hi are the exact bounds of the derivatives of "
            "eq. (3.36) (|sin| <= 1), as used by reproductions/thesis_ch3.py.",
            "The thesis reports its results as figures (Figs. 3.5-3.9) only.",
        ),
        **_common(),
    )
