"""``consensus_network_zamani``: nine single integrators coupled by a complete-graph
Laplacian, in three groups of three (a network of control systems).

Source: Zamani and Arcak [zamani2018compositional], Section 6 (read in the arXiv version
1608.01590v2). The system is

.. math::

    \\dot x = -L x + u, \\qquad y = C x,

with :math:`L` the Laplacian (6.1) of the complete graph on :math:`n = 9` nodes
(:math:`L = nI - \\mathbf 1\\mathbf 1^\\top`), :math:`C` selecting :math:`x_1, x_5, x_9`
(one state of each group of three, :math:`C_{11} = [1\\ 0\\ 0]`, :math:`C_{12} = [0\\ 1\\ 0]`,
:math:`C_{13} = [0\\ 0\\ 1]`). The network is three subsystems
:math:`\\Sigma_i = (0_3, I_3, C_{1i}, I_3, I_3)` (:math:`\\dot x_i = w_i + u_i`,
:math:`y_{1i} = C_{1i}x_i`, :math:`y_{2i} = x_i`) coupled by :math:`M = -L`; ``setup``
holds this decomposition for the compositional methods (:mod:`ddma.methods.compositional`),
and :func:`network` gives it as a core :class:`~ddma.core.Network` (its vector field is the
entry's).

The source synthesises a controller (SCOTS) for the three-dimensional abstraction with the
LTL specification (6.4): stay in :math:`S = [0, 10]^3`, avoid :math:`O_1, \\dots, O_5`, visit
:math:`T_1 = [1, 2]^3` and :math:`T_2 = [8, 9]^3` infinitely often, abstract inputs in
:math:`[-14, 14]^3` (sets of Fig. 3; all on the output :math:`y`). This entry is ddma's
reach-avoid variant of it (**made by ddma, not in the paper**): from states in :math:`T_1`
reach :math:`T_2` avoiding the obstacles. The sets are on the outputs, so they are boxes in
:math:`\\mathbb R^9` that leave the six unmeasured states free, except the state set
:math:`X = [0, 10]^9` (the harness needs a bounded state set; ddma's choice). The source
gives no sampling period and no concrete input bound: :math:`\\tau = 0.05` and
:math:`U = [-15, 15]^9` are ddma's choices (room for the feedback part of the interface).
"""

import numpy as np

from ..core.geometry.sets import UnionSet
from ..core.system.statespace import LinearSystem
from ..core.system.timedomain import ContinuousTime
from ._record import Benchmark, Box, FiniteSet, Source, Specification

N_NODES = 9
GROUPS = (3, 3, 3)
OUTPUT_STATES = (0, 4, 8)
TAU = 0.05
U_BOUND = 15.0
ABSTRACT_U_BOUND = 14.0

#: sets of Fig. 3 on the output y in R^3
S = ((0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
T1 = ((1.0, 1.0, 1.0), (2.0, 2.0, 2.0))
T2 = ((8.0, 8.0, 8.0), (9.0, 9.0, 9.0))
OBSTACLES = (
    ((4.0, 4.0, 4.0), (6.0, 6.0, 6.0)),
    ((7.0, 1.0, 0.0), (9.0, 3.0, 10.0)),
    ((2.0, 7.0, 0.0), (3.0, 8.0, 10.0)),
    ((1.0, 1.0, 5.0), (2.0, 2.0, 10.0)),
    ((8.0, 8.0, 0.0), (9.0, 9.0, 5.0)),
)


def laplacian(n: int = N_NODES) -> np.ndarray:
    """The Laplacian (6.1) of the complete graph on ``n`` nodes."""
    return n * np.eye(n) - np.ones((n, n))


def output_matrix() -> np.ndarray:
    """:math:`C = \\mathrm{diag}(C_{11}, C_{12}, C_{13})`."""
    C = np.zeros((len(OUTPUT_STATES), N_NODES))
    for i, j in enumerate(OUTPUT_STATES):
        C[i, j] = 1.0
    return C


def lift(lo, hi) -> Box:
    """The box of :math:`\\mathbb R^9` whose output coordinates lie in ``[lo, hi]`` (other
    coordinates free)."""
    L = np.full(N_NODES, -np.inf)
    H = np.full(N_NODES, np.inf)
    for i, j in enumerate(OUTPUT_STATES):
        L[j], H[j] = lo[i], hi[i]
    return Box(L, H)


def subsystems() -> list:
    """The three subsystems :math:`(A_i, B_i, C_{1i}, C_{2i}, D_i)` of Section 6 as plain
    matrices (a dict each)."""
    out = []
    for i, k in enumerate(GROUPS):
        C1 = np.zeros((1, k))
        C1[0, i] = 1.0
        out.append({"A": np.zeros((k, k)), "B": np.eye(k), "C1": C1, "C2": np.eye(k),
                    "D": np.eye(k)})  # fmt: skip
    return out


def network(name: str = "consensus network (three groups)"):
    """The entry as a core :class:`~ddma.core.Network` of the three subsystems of Section 6
    (:math:`\\dot x_i = w_i + u_i`, internal input :math:`w_i` on the disturbance channel,
    output :math:`y_{2i} = x_i`), coupled by :math:`w = M y_2` with :math:`M = -L`. Its
    ``system.rhs`` equals the entry's :math:`-Lx + u` (states and inputs unconstrained;
    the network's output is the stacked :math:`y_2 = x`, the entry's is :math:`y = Cx`)."""
    from ..core.network.interconnection import LinearCoupling, interconnect

    comps = []
    for i, d in enumerate(subsystems()):
        k = d["A"].shape[0]
        free = Box(np.full(k, -np.inf), np.full(k, np.inf))
        comps.append(
            LinearSystem(
                A=d["A"],
                B=d["B"],
                E=d["D"],
                C=d["C2"],
                state_space=free,
                input_space=free,
                disturbance=free,
                output_space=free,
                time=ContinuousTime(),
                name=f"group {i + 1}",
            )  # fmt: skip
        )
    return interconnect(comps, disturbance_coupling=LinearCoupling(F_y=-laplacian()), name=name)


def system(initial=None) -> LinearSystem:
    """The continuous-time network :math:`\\dot x = -Lx + u`, :math:`y = Cx` (initial set
    ``initial``, default none)."""
    X = Box(np.full(N_NODES, S[0][0]), np.full(N_NODES, S[1][0]))
    U = Box(np.full(N_NODES, -U_BOUND), np.full(N_NODES, U_BOUND))
    return LinearSystem(
        A=-laplacian(),
        B=np.eye(N_NODES),
        C=output_matrix(),
        state_space=X,
        input_space=U,
        time=ContinuousTime(),
        initial=initial,
        name="consensus network (complete graph, 9 nodes)",
    )


def benchmark() -> Benchmark:
    """ddma's reach-avoid variant of the network example of [zamani2018compositional]."""
    starts = [[1.25, 1.25, 1.25], [1.75, 1.75, 1.75], [1.5, 1.5, 1.5], [1.25, 1.75, 1.5]]
    X0 = FiniteSet([np.repeat(z, GROUPS) for z in starts])
    sys_ = system(X0)
    X, U = sys_.state_space, sys_.input_space
    return Benchmark(
        id="consensus_network_zamani",
        catalogue_id="ZA18-6",
        title="Network of nine coupled integrators (complete graph), reach-avoid on three outputs",
        system=sys_,
        sets={"X": X, "U": U, "X0": X0},
        spec=Specification(
            "reach_avoid",
            {
                "target": lift(*T2),
                "avoid": UnionSet(lift(lo, hi) for lo, hi in OBSTACLES),
            },
            description="from T1 = [1, 2]^3 (outputs), reach T2 = [8, 9]^3 avoiding O1-O5 "
            "(Fig. 3), all coordinates in [0, 10]",
        ),
        tags={"linear", "continuous_time", "network", "path_planning", "ddma_made"},
        source=Source(
            "zamani2018compositional",
            "Section 6, eqs. (6.1), (6.4), Fig. 3",
            "read in arXiv 1608.01590v2; reach-avoid variant of the LTL specification by ddma",
        ),
        setup={
            "tau": TAU,
            "X0_source": "ddma's choice: states with x = P x_hat in T1 (the source starts with "
            "V = 0, i.e. x_i = 1 x_hat_i)",
            "network": {
                "subsystems": subsystems(),
                "coupling": -laplacian(),
                "groups": GROUPS,
                "abstract_input_bound": ABSTRACT_U_BOUND,
            },
            "specification_source": "(6.4): S and not O_i always, T1 and T2 infinitely often",
        },
        reported={"output_error": 0.0, "abstract_dimension": 3, "abstract_input_bound": 14.0},
        status="partial",
        notes=(
            "Read in the arXiv version 1608.01590v2 of the paper, not the TCNS version.",
            "The sampling period, the concrete input bound and the reach-avoid variant are "
            "ddma's choices; the source states none (SCOTS needs a period; it is not printed).",
            "The figure caption says 'Figure 3' while the text refers to 'Figure 6'.",
        ),
    )
