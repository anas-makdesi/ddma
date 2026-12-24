"""``double_integrators_ghasemi``: linear networks of two-dimensional parts in discrete time.

Sources: Ghasemi, Sadraddini and Belta [ghasemi2020compositional], Sec. 7 (HSCC 2020, read as
arXiv:2002.06494v1 and in the printed version), and the longer version [ghasemi2024compositional],
Sec. 7 (read as arXiv:2208.01701v1). Three families, as functions:

- :func:`random_network`: parts at random points of a square with side 100, coupled when closer than
  10 (Case Study 3 of both papers, after Motee and Jadbabaie 2008, with different numbers:
  :data:`PAPER_2020`, :data:`PAPER_2024`);
- :func:`three_parts`: Case Study 1 of the first paper, whose disturbance and input sets are not
  printed;
- :func:`time_varying`: Case Study 2 of the first paper, three parts over a horizon.

The registered entry has two neighbouring parts of the second version of Case Study 3, so that
methods that grid the whole state set can run too (ddma's choice): distance 4 and :math:`\\lambda =
0.1`, so :math:`A_{ij} = 0.02 \\begin{bmatrix} 1 & 1 \\\\ 1 & 1 \\end{bmatrix}`.
"""

import numpy as np

from ..core.statespace import LinearSystem
from ._record import Benchmark, Box, Source, Specification

#: Case Study 3, 2020: own matrices, generators of X, bound of u, half width of d
PAPER_2020 = {
    "A": ((1.0, 1.2), (0.0, 1.0)),
    "B": ((0.0,), (0.2,)),
    "X": ((10.0, 0.0, 10.0), (0.0, 10.0, -10.0)),
    "u": 10.0,
    "d": 0.2,
}
#: Case Study 3, 2024
PAPER_2024 = {
    "A": ((1.0, 0.2), (0.0, 1.0)),
    "B": ((0.0,), (0.2,)),
    "X": ((5.0, 0.0), (0.0, 5.0)),
    "u": 5.0,
    "d": 0.1,
}
SIDE, REACH = 100.0, 10.0
#: the aggregated matrix of Case Study 1, 2020, as printed
A_THREE = (
    (1.0, 1.1, 0.1, 0.01, 0.8, 0.1),
    (0.0, 1.0, 0.1, 0.01, 0.8, 0.1),
    (0.1, 0.01, 1.0, 1.1, 0.4, 0.01),
    (0.1, 0.01, 0.0, 1.0, 0.4, 0.01),
    (0.02, 0.0001, 0.01, 0.0001, 1.0, 1.1),
    (0.02, 0.0001, 0.01, 0.0001, 1.0, 1.0),
)


def _parts(points, lam, paper):
    from ..core.zonotope import Zonotope
    from ..methods.contract_search import LinearPart

    P = np.asarray(points, float)
    X, U = Zonotope(np.zeros(2), paper["X"]), Zonotope([0.0], [[paper["u"]]])
    D = Zonotope(np.zeros(2), paper["d"] * np.eye(2))
    out = []
    for i in range(len(P)):
        dist = np.hypot(P[:, 0] - P[i, 0], P[:, 1] - P[i, 1])
        near = [int(j) for j in np.flatnonzero(dist < REACH) if j != i]
        out.append(
            LinearPart(
                paper["A"],
                paper["B"],
                X,
                U,
                D,
                {j: lam / (1.0 + dist[j]) * np.ones((2, 2)) for j in near},
            )
        )
    return out


def random_network(n_parts: int, lam: float, rng, paper=None):
    """Case Study 3 as a :class:`~ddma.methods.contract_search.LinearNetwork`: ``n_parts`` uniform
    random points (drawn from the generator ``rng``) and the coupling constant ``lam``; ``paper`` is
    :data:`PAPER_2020` (default) or :data:`PAPER_2024`."""
    from ..methods.contract_search import LinearNetwork

    points = rng.uniform(0.0, SIDE, size=(int(n_parts), 2))
    return LinearNetwork(_parts(points, lam, PAPER_2020 if paper is None else paper))


def three_parts(d: float, u: float):
    """Case Study 1 (2020) with :math:`D_i = [-d, d]^2` and :math:`U_i = [-u, u]`, which the paper
    does not print."""
    from ..methods.contract_search import LinearNetwork, LinearPart

    A = np.array(A_THREE)
    s = [slice(2 * i, 2 * i + 2) for i in range(3)]
    X = Box([-1.0, -1.0], [1.0, 1.0])
    return LinearNetwork(
        [
            LinearPart(
                A[s[i], s[i]],
                [[0.0], [0.1]],
                X,
                Box([-u], [u]),
                Box([-d, -d], [d, d]),
                {j: A[s[i], s[j]] for j in range(3) if j != i},
            )
            for i in range(3)
        ]
    )


def half_widths(part: int, t: float, reading: str = "figure") -> np.ndarray:
    """Half widths of :math:`X_i(t)` in Case Study 2 (2020). ``"printed"``: as in the text, where
    the first set has :math:`5 - \\pi t / 15` and :math:`6 - 11 \\pi t / 24`, negative from :math:`t
    = 5`. ``"figure"``: with the missing sines, :math:`5 - \\sin(\\pi t / 15)` and
    :math:`6 - 5.5 \\sin(\\pi t / 12)`, which are the grey boxes of the figure and the formula of
    the 2024 version."""
    if reading not in ("figure", "printed"):
        raise ValueError('reading must be "figure" or "printed"')
    if part == 0 and reading == "printed":
        return np.array([5 - np.pi * t / 15, 6 - 11 * np.pi * t / 24])
    if part == 0:
        return np.array([5 - np.sin(np.pi * t / 15), 6 - 5.5 * np.sin(np.pi * t / 12)])
    if part == 1:
        return np.array([5 - 2 * np.sin(np.pi * t / 8), 6 - 5.5 * np.sin(np.pi * t / 20)])
    return np.array([5 - t / 5, 5 - t / 5])


def time_varying(horizon: int = 14, reading: str = "figure"):
    """Case Study 2 (2020): three coupled parts whose state sets change with time
    (:func:`half_widths`)."""
    from ..core.zonotope import Zonotope
    from ..methods.contract_search import LinearNetwork, LinearPart

    C = 0.002 * np.ones((2, 2))
    return LinearNetwork(
        [
            LinearPart(
                [[1.0, 1.1], [0.0, 1.0]],
                [[0.0], [0.1]],
                [
                    Zonotope(np.zeros(2), np.diag(half_widths(i, t, reading)))
                    for t in range(horizon + 1)
                ],
                Box([-10.0], [10.0]),
                Box([-0.4, -0.4], [0.4, 0.4]),
                {j: C for j in near},
            )
            for i, near in enumerate(((1,), (0, 2), (1,)))
        ],
        horizon,
    )


def benchmark() -> Benchmark:
    """Two coupled double integrators, all states to be kept in [-5, 5]."""
    p = PAPER_2024
    A = 0.02 * np.ones((4, 4))
    B = np.zeros((4, 2))
    for i in range(2):
        A[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = p["A"]
        B[2 * i : 2 * i + 2, i : i + 1] = p["B"]
    X = Box([-5.0] * 4, [5.0] * 4)
    U = Box([-p["u"]] * 2, [p["u"]] * 2)
    return Benchmark(
        id="double_integrators_ghasemi",
        catalogue_id="C11",
        title="Two coupled double integrators with disturbances",
        system=LinearSystem(
            A,
            B,
            state_space=X,
            input_space=U,
            E=np.eye(4),
            disturbance=Box([-p["d"]] * 4, [p["d"]] * 4),
            name="two double integrators",
        ),
        sets={"X": X, "U": U},
        spec=Specification("safety", {"safe": X}, description="every state in [-5, 5]"),
        tags={"linear", "bounded_noise", "network", "python_only"},
        source=Source("ghasemi2024compositional", "Sec. 7, Case Study 3 (arXiv:2208.01701v1)"),
        setup={"network": {"components": ((0, 1), (2, 3)), "inputs": ((0,), (1,))}},
        reported={},
        status="verified",
        notes=(
            "The source has 5 to 5000 parts at random points; two parts at distance 4 with "
            "lambda = 0.1 are ddma's choice.",
        ),
    )
