"""``rooms3_swikir``, ``rooms4_meyer``: a ring of heated rooms (a network of scalar control
systems).

Source: Swikir and Zamani [swikir2019compositional], Section 4.1 (read as arXiv:1805.06271v2),
adapted there from Meyer, Girard and Witrant [meyer2018compositional]. Room :math:`i` has the
temperature :math:`T_i`, the heater valve :math:`u_i \\in [0, 0.6]` and two neighbours,

.. math::

    T_i^+ = (1 - 2a - b - m u_i) T_i + a (T_{i-1} + T_{i+1}) + b T_e + m T_h u_i,

indices modulo :math:`n`, with :math:`a = 0.45`, :math:`b = 0.045`, :math:`m = 0.09`,
:math:`T_e = -1` and :math:`T_h = 50` degrees C (the source writes :math:`\\alpha, \\beta, \\mu`).
The source takes :math:`n = 1000` rooms and the comfort zone :math:`[19, 21]` for every room.
:func:`rooms` builds a ring of any length with any parameters. The entry has :math:`n = 3`, the
smallest ring, so that methods that grid the whole state set can run too (ddma's choice).

``rooms4_meyer`` is the first case of Meyer, Girard and Witrant [meyer2018compositional], Section
VI (read as arXiv:1704.07124v2): the same equation and numbers, :math:`n = 4`, and a different
comfort zone per room. It is not in the registry of :mod:`ddma.benchmarks`, because running every
method on four states and four inputs takes several minutes; pass :func:`benchmark_meyer` to
:func:`ddma.comparison.compare`.
"""

import numpy as np

from ..core.system.statespace import DiscreteTimeSystem
from ._record import Benchmark, Box, Source, Specification

A, B, M = 0.45, 0.045, 0.09
T_E, T_H = -1.0, 50.0
U_MAX = 0.6
COMFORT = (19.0, 21.0)


def rooms(n, a=A, b=B, m=M, T_e=T_E, T_h=T_H, u_max=U_MAX, safe=COMFORT, name=""):
    """The ring of ``n >= 3`` rooms as a :class:`~ddma.core.DiscreteTimeSystem` on the box
    ``safe`` (a pair of bounds for every room, or a :class:`~ddma.core.Box` with one interval per
    room)."""
    n = int(n)
    if n < 3:
        raise ValueError("a ring in which every room has two neighbours needs n >= 3")
    X = safe if isinstance(safe, Box) else Box(np.full(n, safe[0]), np.full(n, safe[1]))
    if X.dim != n:
        raise ValueError(f"safe must have one interval per room ({n}), not {X.dim}")

    def step(x, u, w):
        near = np.roll(x, 1, axis=1) + np.roll(x, -1, axis=1)
        return (1 - 2 * a - b - m * u) * x + a * near + b * T_e + m * T_h * u

    return DiscreteTimeSystem(
        step,
        X,
        Box(np.zeros(n), np.full(n, float(u_max))),
        state_names=tuple(f"T{i + 1}" for i in range(n)),
        input_names=tuple(f"u{i + 1}" for i in range(n)),
        name=name or f"rooms{n}",
    )


def jacobian_bounds(X, a=A, b=B, m=M, T_h=T_H, u_max=U_MAX):
    """``(J_lo, J_hi)``, each ``(n, 2 n)``: the exact bounds of the derivatives of
    :func:`rooms` in :math:`(x, u)` on the box ``X`` and :math:`U = [0, u_{max}]^n`."""
    n = X.dim
    eye = np.eye(n)
    near = a * (np.roll(eye, 1, axis=1) + np.roll(eye, -1, axis=1))
    lo = np.hstack([near + (1 - 2 * a - b - m * u_max) * eye, m * np.diag(T_h - X.hi)])
    hi = np.hstack([near + (1 - 2 * a - b) * eye, m * np.diag(T_h - X.lo)])
    return lo, hi


def benchmark() -> Benchmark:
    """Three rooms, every temperature to be kept in [19, 21] degrees C."""
    system = rooms(3)
    S = system.state_space
    return Benchmark(
        id="rooms3_swikir",
        catalogue_id="70",
        title="Ring of three heated rooms",
        system=system,
        sets={"X": S, "U": system.input_space},
        spec=Specification(
            "safety", {"safe": S}, description="every temperature in [19, 21] degrees C"
        ),
        tags={"monotone", "network"},
        source=Source(
            "swikir2019compositional", "Section 4.1, unnumbered equation (arXiv:1805.06271v2)"
        ),
        setup={"network": {"components": ((0,), (1,), (2,))}},
        reported={},
        status="verified",
        notes=(
            "The source has n = 1000 rooms; n = 3 is ddma's choice.",
            "The source states no state set; X is the comfort zone.",
        ),
    )


def benchmark_meyer() -> Benchmark:
    """Four rooms with a comfort zone each, [17, 22], [19, 22], [20, 23] and [20, 22] degrees C."""
    system = rooms(4, safe=Box([17, 19, 20, 20], [22, 22, 23, 22]))
    S = system.state_space
    return Benchmark(
        id="rooms4_meyer",
        catalogue_id="71",
        title="Ring of four heated rooms with different comfort zones",
        system=system,
        sets={"X": S, "U": system.input_space},
        spec=Specification(
            "safety", {"safe": S}, description="every temperature in the comfort zone of its room"
        ),
        tags={"monotone", "network"},
        source=Source("meyer2018compositional", "Section VI, Tables I and II (arXiv:1704.07124v2)"),
        setup={"network": {"components": ((0,), (1,), (2,), (3,))}},
        reported={
            # winning cells with 10 cells per state axis and 3 input values per room, of 10000
            "winning_cells_centralized": 8900,
            "winning_cells_overlapping": 8710,
            "winning_cells_no_overlap": 0,
        },
        status="verified",
        notes=("The state set is the safe set (Assumption 1 of the source).",),
    )
