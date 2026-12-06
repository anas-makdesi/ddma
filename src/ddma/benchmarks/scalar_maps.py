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

from ._record import Benchmark, Box, Noise, Source, Specification, System

LO, HI, W_BOUND = -np.pi, np.pi, 0.1


def f_tac(x, u, w):
    """Eq. (37) of TAC 2024 at the regressors ``u`` (K, 2), plus ``w`` (K, 1)."""
    return (2 * (np.sin(u[:, 0]) + np.sin(u[:, 1]) + u[:, 0] + u[:, 1]))[:, None] + w


def f_thesis(x, u, w):
    """Eq. (3.36) of the thesis at the regressors ``u`` (K, 2), plus ``w`` (K, 1)."""
    return (np.cos(u[:, 0]) + 0.5 * np.cos(u[:, 1]))[:, None] + w


def _map(f):
    return System(
        f, "map", n_x=0, n_u=2, n_w=1, n_r=1, input_names=("z1", "z2"), disturbance_names=("w",)
    )


def _common():
    return {
        "sets": {"Z": Box([LO, LO], [HI, HI])},
        "noise": Noise(process=Box([-W_BOUND], [W_BOUND]), data_law="uniform"),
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
