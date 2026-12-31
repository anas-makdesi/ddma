"""C10 ``nonlinear_ring_samari``: a ring of scalar agents that are not affine in the input, with
nonlinear couplings (Samari, Nejati and Lavaei, IEEE TAC 2026).

Source: [samari2026smallgain], Sec. VII-C. Discrete time, no disturbance, indices modulo M:

.. math::

    x_i^+ &= 0.6 \\tanh(x_i) + 0.06 \\sin(x_i + u_i) + 0.03 u_i^3 + w_i, \\\\
    w_i &= 0.16 (x_{i-1}^3 + x_{i+1}^3) + \\ln(1 + (x_{i-1} x_{i+1})^2),

on :math:`X_i = [-0.25, 0.25]` with inputs :math:`\\{-2, -1.5, \\dots, 2\\}`. The specification is
to stay in X. The source has more than 1000 agents, the entry has 10 (:func:`ring` takes any
number).
"""

import numpy as np

from ..core.system.statespace import DiscreteTimeSystem
from ._record import Benchmark, Box, Source, Specification

N_RING = 10
X_AGENT = 0.25
U_AGENT = 2.0


def agent(x, u, w):
    """One step of one agent, entry by entry (arrays of one shape, or broadcast)."""
    return 0.6 * np.tanh(x) + 0.06 * np.sin(x + u) + 0.03 * np.asarray(u) ** 3 + w


def coupling(left, right):
    """The signal an agent gets from its two neighbours."""
    return 0.16 * (left**3 + right**3) + np.log1p((left * right) ** 2)


def coupling_range() -> tuple:
    """Smallest and largest coupling signal when both neighbours lie in [-b, b], b = 0.25.

    The largest is at (b, b). The smallest is :math:`-0.16 b^3 = -0.0025`, at (-b, 0) [elementary].
    With one neighbour at or above 0 this is clear. Otherwise let :math:`a \\ge c \\ge 0` be the two
    absolute values: the claim is :math:`0.16 c^3 \\le \\ln(1 + a^2 c^2) + 0.16 (b^3 - a^3)`. For
    :math:`a^3 \\le b^3 / 2` the last term is enough, and for larger a, so :math:`a \\ge 0.198`,
    :math:`\\ln(1 + a^2 c^2) \\ge 0.99 a^2 c^2 \\ge 0.16 a c^2 \\ge 0.16 c^3`."""
    return -0.16 * X_AGENT**3, float(coupling(X_AGENT, X_AGENT))


def ring(x, u, w=None):
    """Successors for rows of ``x`` and ``u`` of shape (k, M), any number M of agents."""
    return agent(x, u, coupling(np.roll(x, 1, axis=1), np.roll(x, -1, axis=1)))


def benchmark() -> Benchmark:
    """The ring with ten agents."""
    X = Box(-X_AGENT * np.ones(N_RING), X_AGENT * np.ones(N_RING))
    U = Box(-U_AGENT * np.ones(N_RING), U_AGENT * np.ones(N_RING))
    return Benchmark(
        id="nonlinear_ring_samari",
        catalogue_id="C10",
        title="Ring of ten scalar agents with nonlinear couplings (Samari et al. 2026)",
        system=DiscreteTimeSystem(
            ring, X, U,
            state_names=tuple(f"x{i}" for i in range(1, N_RING + 1)),
            input_names=tuple(f"u{i}" for i in range(1, N_RING + 1)),
            name="ring of scalar agents",
        ),
        sets={"X": X, "U": U, "X_data": X, "U_data": U},
        spec=Specification("safety", {"safe": X}, description="every state stays in [-0.25, 0.25]"),
        tags={"nonlinear", "deterministic", "bounded_derivatives", "scalable"},
        source=Source("samari2026smallgain", "Sec. VII-C (unnumbered)", "arXiv:2411.06743v2"),
        setup={"N": N_RING, "input_step": 0.5, "sigma": 0.05, "gamma": 0.91},
        reported={"mu": -0.0233, "lipschitz": 0.3133},
        status="partial",
        notes=(
            "The source has more than 1000 agents; ten are used here.",
            "The source's inputs are the nine points of a grid of [-2, 2] per agent; the entry has "
            "the interval.",
        ),
    )  # fmt: skip
