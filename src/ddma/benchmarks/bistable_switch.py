"""P2 ``bistable_switch_dutreix``: a nonlinear monotone switch with cut-off Gaussian noise.

Source: Dutreix and Coogan [dutreix2021specification], Sec. VII, eq. (17) (read in arXiv
1903.02191v2):

.. math::

    x_1^+ &= x_1 + (-a x_1 + x_2) \\Delta T + \\varsigma_1, \\\\
    x_2^+ &= x_2 + \\Bigl(\\frac{x_1^2}{x_1^2 + 1} - b x_2\\Bigr) \\Delta T + \\varsigma_2,

with :math:`a = 1.3`, :math:`b = 0.25`, :math:`\\Delta T = 0.05` and independent
:math:`\\varsigma_i`, Gaussian with mean -0.3 and variance 0.1, cut off to
:math:`[-0.4, -0.2]`. A state that the noise would push out of the domain :math:`D` stays on
its boundary (ddma: coordinate by coordinate). :math:`D = [0, 4]^2` and the
labelled cells are printed only in Figs. 6 and 7.

Majumdar, Mallik, Schmuck and Soudjani [majumdar2024symbolic], Sec. 6, add the input
:math:`u \\in \\{-0.05, 0, 0.05\\}^2` to the right-hand side: :func:`controlled` and
:func:`controlled_goal` (read in arXiv 2101.00834v3).
"""

import numpy as np

from ..core.geometry.sets import Box, FiniteSet
from ..core.goal.automata import read_hoa
from ..core.system.noise import GaussianNoise
from ..core.system.statespace import DiscreteTimeSystem
from ..core.system.stochastic import StochasticSystem
from ._record import Benchmark, Source, Specification
from .random_linear import PROBABILISTIC

A, B, DT = 1.3, 0.25, 0.05
MEAN, VARIANCE = -0.3, 0.1  # before the cut-off
D = Box([0.0, 0.0], [4.0, 4.0])
CUT_OFF = Box([-0.4, -0.4], [-0.2, -0.2])
#: the cells labelled A in Fig. 6 (specification 1)
A_CELLS = {
    "A1": Box([1, 1], [2, 2]),
    "A2": Box([2, 1], [3, 2]),
    "A3": Box([2, 2], [3, 3]),
}
#: the labelled cells of Fig. 7 (specification 2)
GOAL_2_CELLS = {
    "A": (Box([0, 0], [1, 1]),),
    "B": (
        Box([0, 3], [1, 4]),
        Box([1, 1], [2, 2]),
        Box([3, 1], [4, 2]),
        Box([3, 0], [4, 1]),
    ),
    "C": (Box([2, 3], [3, 4]),),
}

#: specification 1, ``G ((!A & X A) -> (X X A & X X X A))``. State 0: nothing to watch; 1: the last
#: letter was not A; 2, 3: A must hold for two more letters, one more
GOAL_1 = """HOA: v1
States: 4
Start: 0
AP: 1 "A"
Acceptance: 0 t
--BODY--
State: 0
[0] 0
[!0] 1
State: 1
[!0] 1
[0] 2
State: 2
[0] 3
State: 3
[0] 0
--END--"""

#: specification 2, ``(F G A -> F B) & (F C -> G !B)``. State 0: neither B nor C so far; 1: B; 2: C
GOAL_2 = """HOA: v1
States: 3
Start: 0
AP: 3 "A" "B" "C"
Acceptance: 1 Inf(0)
--BODY--
State: 0
[0&!1&!2] 0
[!0&!1&!2] 0 {0}
[1&!2] 1 {0}
[0&!1&2] 2
[!0&!1&2] 2 {0}
State: 1
[!2] 1 {0}
State: 2
[0&!1] 2
[!0&!1] 2 {0}
--END--"""


#: the inputs of the controlled switch, in both coordinates
INPUTS = (-0.05, 0.0, 0.05)
#: the labelled cells of the controlled switch for its goal 2, by their lower corners
CONTROLLED_GOAL_2_CELLS = {
    "A": (Box([1, 1], [2, 2]), Box([2, 1], [3, 2]), Box([2, 2], [3, 3])),
    "B": (Box([0, 0], [1, 1]),),
    "C": (
        Box([0, 3], [1, 4]),
        Box([3, 1], [4, 2]),
        Box([3, 2], [4, 3]),
        Box([1, 1], [2, 2]),
    ),
    "D": (Box([2, 3], [3, 4]),),
}
#: goal 2 of the controlled switch, ``(G F B -> F C) & (F D -> G !C)``. State 0: neither C nor D so
#: far, B may hold finitely often only; 1: C; 2: D, B may hold finitely often only
CONTROLLED_GOAL_2 = """HOA: v1
States: 3
Start: 0
AP: 3 "B" "C" "D"
Acceptance: 1 Fin(0)
--BODY--
State: 0
[!0&!1&!2] 0
[0&!1&!2] 0 {0}
[1&!2] 1
[!0&!1&2] 2
[0&!1&2] 2 {0}
State: 1
[!2] 1
State: 2
[!0&!1] 2
[0&!1] 2 {0}
--END--"""


def goal(number: int, partition) -> tuple:
    """Specification 1 or 2 of the source for a partition that refines the 4 x 4 cells of Figs. 6
    and 7: ``(automaton, masks over the cells, comparison, probability)``. The source gives the
    formulas; the automata are written by hand for ddma."""
    if number not in (1, 2):
        raise ValueError("the source has the specifications 1 and 2")
    boxes = {"A": tuple(A_CELLS.values())} if number == 1 else GOAL_2_CELLS
    return (
        read_hoa(GOAL_1 if number == 1 else GOAL_2),
        _masks(boxes, partition),
        *((">=", 0.8), ("<=", 0.9))[number - 1],
    )


def _masks(boxes, partition) -> dict:
    """Which cells of a refinement of the unit cells lie in the boxes of each name."""
    lo, hi = partition.cell_boxes(np.arange(partition.n_cells))
    x = (lo + hi) / 2
    return {name: np.any([A.contains(x) for A in v], axis=0) for name, v in boxes.items()}


def controlled_goal(number: int, partition) -> tuple:
    """Goal 1 or 2 of the controlled switch [majumdar2024symbolic], Sec. 6, for a partition that
    refines the 4 x 4 unit cells: ``(automaton, masks over the cells)``. Goal 1 is the formula of
    specification 1 above, on the same cells. The automaton of goal 2 is written by hand for
    ddma. Both goals and their cells are also those of [dutreix2022abstraction], Sec. 6.2, where the
    sets B, C, D of goal 2 are called A, B, C."""
    if number not in (1, 2):
        raise ValueError("the source has the goals 1 and 2")
    if number == 1:
        return read_hoa(GOAL_1), _masks({"A": tuple(A_CELLS.values())}, partition)
    boxes = {name: CONTROLLED_GOAL_2_CELLS[name] for name in "BCD"}
    return read_hoa(CONTROLLED_GOAL_2), _masks(boxes, partition)


def noise_free(x, u, w):
    """The right-hand side of eq. (17) without the noise."""
    x1, x2 = x[:, 0], x[:, 1]
    q = x1**2
    return np.stack([x1 + (-A * x1 + x2) * DT, x2 + (q / (q + 1) - B * x2) * DT], axis=1)


def noise_free_box(x_lo, x_hi, u_lo, u_hi):
    """The successors of a cell without the noise: on :math:`x \\ge 0` the map increases in
    both states, so the box is spanned by the images of the two corners [elementary]."""
    if np.any(np.asarray(x_lo) < 0):
        raise ValueError("eq. (17) is increasing for x >= 0 only")
    return noise_free(x_lo, u_lo, None), noise_free(x_hi, u_hi, None)


def system(idle_input: bool = False) -> StochasticSystem:
    """The system of eq. (17). It has no input; with ``idle_input`` it gets one with the single
    value 0 and no effect, for methods that need an input."""
    U = FiniteSet([[0.0]]) if idle_input else Box([], [])
    nominal = DiscreteTimeSystem(noise_free, D, U, state_names=("x1", "x2"), name="bistable switch")
    noise = GaussianNoise(MEAN, std=np.full(2, np.sqrt(VARIANCE)), support=CUT_OFF)
    return StochasticSystem.from_nominal(nominal, noise, nominal_box=noise_free_box, clip_to=D)


def controlled(inputs=None) -> StochasticSystem:
    """The controlled switch of [majumdar2024symbolic], Sec. 6: the input, one of nine values, is
    added to both states; noise and domain as in eq. (17). ``inputs``: another input set, such as
    the box :math:`[-0.05, 0.05]^2` of [dutreix2022abstraction], eq. (13)."""

    def step(x, u, w):
        return noise_free(x, u, w) + u

    def step_box(x_lo, x_hi, u_lo, u_hi):
        lo, hi = noise_free_box(x_lo, x_hi, u_lo, u_hi)
        return lo + u_lo, hi + u_hi

    U = FiniteSet([[a, b] for a in INPUTS for b in INPUTS]) if inputs is None else inputs
    nominal = DiscreteTimeSystem(
        step, D, U, state_names=("x1", "x2"), input_names=("u1", "u2"), name="controlled switch"
    )
    noise = GaussianNoise(MEAN, std=np.full(2, np.sqrt(VARIANCE)), support=CUT_OFF)
    return StochasticSystem.from_nominal(nominal, noise, nominal_box=step_box, clip_to=D)


def benchmark() -> Benchmark:
    """The case study of [dutreix2021specification]."""
    switch = system()
    return Benchmark(
        id="bistable_switch_dutreix",
        catalogue_id="P2",
        title="Nonlinear monotone switch with cut-off Gaussian noise",
        system=switch,
        sets={"X": D, "U": switch.input_space},
        spec=Specification(
            PROBABILISTIC,
            A_CELLS,
            formula="P>=0.80 [G ((!A & X A) -> (X X A & X X X A))]",
            description="the source's specification 1 (A is the union of A1 to A3): whoever "
            "enters A stays there for at least two more steps",
        ),
        tags={"stochastic", "nonlinear", "monotone", "verification", "python_only"},
        source=Source(
            "dutreix2021specification",
            "Sec. VII, eq. (17), Fig. 6",
            "read in arXiv 1903.02191v2",
        ),
        setup={
            "parameters": {"a": A, "b": B, "dT": DT},
            "partition": (4, 4),
            "stop_spec1": 0.13,
            "stop_spec2": 0.1,
        },
        reported={
            "states_spec1": 3531,
            "refinements_spec1": 12,
            "states_spec2": 4845,
            "refinements_spec2": 13,
        },
        notes=(
            "Specification 2, P<=0.90 [(F G A -> F B) & (F C -> G !B)], uses other cells: A "
            "[0,1]x[0,1]; B [0,1]x[3,4], [1,2]x[1,2], [3,4]x[1,2], [3,4]x[0,1]; C [2,3]x[3,4] "
            "(Fig. 7).",
            "With the printed noise (mean -0.3) x2 falls by at least 0.15 per step until it "
            "reaches 0: the noise-free part raises it by at most 0.05.",
            "The numbers of states and refinements are those of the source's refinement "
            "algorithm; ddma's version of it is ddma.methods.goal_refinement.",
        ),
    )
