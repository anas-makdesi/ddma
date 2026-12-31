"""C12 ``sirs_epidemic``: an epidemic whose infection rate is set by public measures.

Source: Ding, Hashimoto and Takai [ding2023synthesis], Secs. 2 and 4 (arXiv 2310.09480v1). The
state is :math:`x = (S, I)`, the fractions of susceptible and infected people; the rest,
:math:`R = 1 - S - I`, has recovered and loses its immunity at the rate :math:`\\xi`:

.. math::

    \\dot S = -u S I + \\xi (1 - S - I), \\qquad \\dot I = u S I - \\gamma I,

with :math:`\\gamma = 0.15`, :math:`\\xi = 0.02` per day and three infection rates
:math:`u \\in \\{0.26, 0.22, 0.17\\}` (no intervention, pre-emergency, state of emergency). Goal:
from :math:`X_S = \\{S \\ge 0.45, I \\le 0.10\\}` reach :math:`X_F = \\{S \\ge 0.60, I \\le 0.05\\}`
without leaving :math:`X_S`, then stay there.

The source changes the measure when :math:`I` has changed by a threshold;
``reproductions/arxiv2023_ding.py`` regenerates its example
(:mod:`ddma.methods.event_lines`). This entry is the reach part of it for the comparison: the
harness samples it every ``setup["tau"]`` = 1 day (ddma's choice, the source has no clock) with
classical Runge-Kutta. The source does not print its set of initial states; the entry's ``X0``
holds the five starts of its Figs. 4 and 5. The time unit is not printed either; a day is what
its rates mean for the epidemic it takes them from.
"""

import numpy as np

from ..core.geometry.sets import Box, FiniteSet
from ..core.system.statespace import ContinuousTimeSystem
from ._record import Benchmark, Source, Specification

GAMMA = 0.15  # recovery rate
XI = 0.02  # rate at which immunity is lost
RATES = (0.26, 0.22, 0.17)  # no intervention, pre-emergency, state of emergency
SAFE = Box([0.45, 0.0], [1.0, 0.10])
TARGET = Box([0.60, 0.0], [1.0, 0.05])
STARTS = ((0.50, 0.07), (0.65, 0.07), (0.80, 0.07), (0.80, 0.055), (0.80, 0.085))
#: base sampling period of the harness (days); not from the source
TAU = 1.0


def vector_field(x, u, w=None):
    """:math:`f((S, I), u)` for batches ``x`` (k, 2), ``u`` (k, 1); no disturbance."""
    x, u = np.atleast_2d(np.asarray(x, float)), np.atleast_2d(np.asarray(u, float))
    S, J, v = x[:, 0], x[:, 1], u[:, 0]  # J: the infected, I in the text
    return np.stack([-v * S * J + XI * (1 - S - J), (v * S - GAMMA) * J], axis=1)


def decomposition(x, x_hat, u):
    """The source's decomposition function (9), (10) for rows, valid where :math:`S, I \\ge 0`
    (Prop. 2)."""
    S, J = x[:, 0], x[:, 1]
    Sh, Jh, v = x_hat[:, 0], x_hat[:, 1], u[:, 0]
    grow = v * S - GAMMA
    return np.stack([-v * Sh * Jh + XI * (1 - Sh - Jh), grow * np.where(grow >= 0, J, Jh)], axis=1)


def tight_decomposition(x, x_hat, u):
    """A sharper one: only the *other* coordinate has to be split, so each speed is taken at its
    own coordinate of ``x`` ([meyer2021interval], Prop. 4.1: the diagonal of the Jacobian is
    free). Valid where :math:`S, I \\ge 0`."""
    S, J, Jh, v = x[:, 0], x[:, 1], x_hat[:, 1], u[:, 0]
    return np.stack([-v * S * Jh + XI * (1 - S - Jh), (v * S - GAMMA) * J], axis=1)


def exists(x):
    """Whether :math:`S, I \\ge 0` and :math:`S + I \\le 1` (up to rounding): the states of a
    population, which no run leaves."""
    x = np.atleast_2d(x)
    return np.all(x >= -1e-9, axis=1) & (x.sum(axis=1) <= 1 + 1e-9)


def lipschitz_matrix() -> np.ndarray:
    """:math:`L` of [reissig2017feedback], Thm. VIII.5, on ``SAFE`` for :math:`u \\le 0.26`:
    :math:`\\partial_S \\dot S = -u I - \\xi \\le -\\xi`,
    :math:`|\\partial_I \\dot S| = u S + \\xi \\le 0.28`,
    :math:`|\\partial_S \\dot I| = u I \\le 0.026`,
    :math:`\\partial_I \\dot I = u S - \\gamma \\le 0.11` [elementary]."""
    u, most = max(RATES), float(SAFE.hi[1])
    return np.array([[-XI, u + XI], [u * most, u - GAMMA]])


def benchmark() -> Benchmark:
    """The reach part of the example of [ding2023synthesis], Sec. 4."""
    U, X0 = FiniteSet([[u] for u in RATES]), FiniteSet([list(s) for s in STARTS])
    return Benchmark(
        id="sirs_epidemic",
        catalogue_id="C12",
        title="Epidemic (SIRS) with three levels of public measures",
        system=ContinuousTimeSystem(
            vector_field,
            SAFE,
            U,
            initial=X0,
            state_names=("S", "I"),
            input_names=("infection rate",),
            name="sirs",
        ),
        sets={"X": SAFE, "U": U, "X0": X0},
        spec=Specification(
            "reach_avoid",
            {"target": TARGET},
            description="reach S >= 0.60, I <= 0.05 while keeping S >= 0.45, I <= 0.10",
        ),
        tags={"nonlinear", "continuous_time"},
        source=Source(
            "ding2023synthesis",
            "eqs. (1)-(5), Table 1, Figs. 4 and 5",
            "read in arXiv 2310.09480v1; its controller changes the input at events, not on a "
            "clock",
        ),
        setup={
            "parameters": {"gamma": GAMMA, "xi": XI},
            "tau": TAU,
            "X0_source": "the starts of Figs. 4 and 5 (the set X_0 itself is not printed)",
            "grid_source": "S and I on multiples of 0.01",
            "thresholds": (0.01, 0.02, 0.03),
        },
        reported={"starts_reaching_target": 5},
        status="partial",
        notes=(
            "The harness holds inputs for whole days; the source changes them when I has "
            "changed by 0.01, 0.02 or 0.03.",
            "The staying part of the source's goal is in reproductions/arxiv2023_ding.py.",
        ),
    )
