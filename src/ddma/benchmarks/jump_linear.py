"""P6 ``jump_linear_julius`` and P7 ``chain_automaton_julius``: random linear systems in
continuous time with noise and jumps that vanish at the origin.

Source: Julius and Pappas [julius2009approximations], Secs. V-A and V-B. Both ask how far the
output of a simpler system can get from that of the original one during a whole run.
"""

from dataclasses import replace

import numpy as np

from ..core.geometry.sets import Box
from ..core.system.stochastic_ct import LinearJump, LinearJumpDiffusion
from ..methods.stochastic_bisimulation import LinearHybridAutomaton, Location, Transition
from ._record import Benchmark, Source, Specification


def _whole(n: int) -> Box:
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def _source(where: str) -> Source:
    return Source("julius2009approximations", where, "read in the author's copy of the paper")


# ---------------------------------------------------------------- P6, Sec. V-A

A = np.zeros((6, 6))
A[0:2, 0:2] = [[-1, -10], [10, -1]]
A[2:4, 2:4] = [[-2, -20], [20, -1]]
A[4:6, 4:6] = [[-2, 0], [0, -2.5]]
F = 0.5 * np.array(
    [
        [1, 0, 0, 0, 1, 1],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 1, 1],
        [0, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 0, 1],
        [0, 0, 1, 0, 1, 0],
    ]
)
C = np.array([[0.84, -1.03, 1.07, -0.88, 0.5, 0.0], [-0.60, -1.35, -0.26, -0.27, 0.0, -0.5]])
#: a jump moves the state by 0.7 x, so it lands on 1.7 x
JUMP = LinearJump(0.5, 0.7 * np.eye(6))

#: the source's M for the system and its first four states, upper triangle as printed
_M_UPPER = (
    (5.1441, -0.1392, 0.3387, -0.5431, -0.0103, 0.0996, -4.9, 0.1364, -0.3405, 0.5387),
    (5.4557, 0.2, 0.4068, -0.3304, 0.1765, 0.1336, -5.2081, -0.1979, -0.4135),
    (4.0435, -0.0553, 0.0441, -0.0840, -0.3420, -0.2003, -3.9511, 0.0589),
    (3.8735, -0.1853, 0.1476, 0.5424, -0.4074, -0.0533, -3.7816),
    (1.0846, 0.4943, 0.0119, 0.3136, -0.0427, 0.1718),
    (1.0789, -0.0894, -0.2122, 0.0847, -0.1570),
    (5.0742, -0.1377, 0.3445, -0.5464),
    (5.3785, 0.2024, 0.4135),
    (4.0445, -0.0556),
    (3.8758,),
)


def printed_matrix(corrected: bool = False) -> np.ndarray:
    """The source's :math:`M` (Sec. V-A.1), states :math:`(x_1, \\dots, x_6, x'_1, \\dots, x'_4)`.

    As printed it violates condition (40). ``corrected``: with +0.0533 instead of -0.0533 in the
    fourth row and column of :math:`M_{12}` both conditions hold up to the printed digits
    (found by ddma)."""
    M = np.zeros((10, 10))
    for i, row in enumerate(_M_UPPER):
        M[i, i:] = row
    if corrected:
        M[3, 8] = 0.0533
    return np.triu(M) + np.triu(M, 1).T


def benchmark_jump_linear() -> Benchmark:
    """The first example of [julius2009approximations]."""
    system = LinearJumpDiffusion(
        A=A,
        F=[F],
        C=C,
        jumps=(JUMP,),
        state_space=_whole(6),
        input_space=_whole(0),
        output_space=_whole(2),
        initial=Box(np.ones(6), np.ones(6)),
        name="six states",
    )
    return Benchmark(
        id="jump_linear_julius",
        catalogue_id="P6",
        title="Linear system with 6 states, Brownian noise and jumps proportional to the state",
        system=system,
        sets={"X": system.state_space, "U": system.input_space, "X0": system.initial},
        spec=Specification(
            "none",
            description="bound the largest output gap to a system with 4 states, to one without "
            "Brownian noise and to one without jumps",
        ),
        tags={"stochastic", "stable", "autonomous", "python_only"},
        source=_source("Sec. V-A, eqs. (48), (49)"),
        setup={
            "X0_source": "x_0 in Secs. V-A.1 and V-A.2",
            "kept_states": (0, 1, 2, 3),
            "probability": 0.25,
            "M_printed": printed_matrix(),
            "M_corrected": printed_matrix(corrected=True),
        },
        # dashed lines read off Figs. 2 to 4 (about 0.02)
        reported={"level_reduced": 1.53, "level_no_noise": 3.75, "level_no_jumps": 1.52},
        notes=(
            "The start (1, ..., 1) is stated for the first two comparisons; for the third the "
            "source draws it at random and does not print it.",
            "The entry -0.0533 of the printed M_12 has the wrong sign (found by ddma): with it "
            "condition (40) fails, with +0.0533 both conditions hold up to the printed digits.",
        ),
    )


# ---------------------------------------------------------------- P7, Sec. V-B

LOCATIONS = 21
RATE = 0.02
#: change of the frequency from one location to the next -> half-width of the 90 % band (Fig. 7)
ALPHAS = {0.005: 0.43, 0.01: 0.84, 0.02: 1.58}


def chain_automaton(alpha: float, locations: int = LOCATIONS) -> LinearHybridAutomaton:
    """The chain of [julius2009approximations], Sec. V-B: in location :math:`i` an oscillator
    with frequency :math:`0.1 (1 + \\alpha i)`, transitions to both neighbours at rate 0.02."""

    def oscillator(i):
        w = 0.1 * (1 + alpha * i)
        return Location([[-0.01, -w], [w, -0.01]], [[0.0, 1.0]], 0.1 * np.eye(2))

    return LinearHybridAutomaton(
        tuple(oscillator(i) for i in range(locations)),
        tuple(
            Transition(i, j, RATE)
            for i in range(locations)
            for j in (i - 1, i + 1)
            if 0 <= j < locations
        ),
        name=f"chain of {locations} oscillators",
    )


def benchmark_chain_automaton() -> Benchmark:
    """The second example of [julius2009approximations], for the smallest :math:`\\alpha`."""
    automaton = chain_automaton(0.005)
    x0 = automaton.state(LOCATIONS // 2, np.ones(2))
    system = replace(automaton.to_system(), initial=Box(x0, x0))
    return Benchmark(
        id="chain_automaton_julius",
        catalogue_id="P7",
        title="Oscillator that switches at random between 21 frequencies",
        system=system,
        sets={"X": system.state_space, "U": system.input_space, "X0": system.initial},
        spec=Specification(
            "none",
            description="bound the largest output gap to one oscillator with the frequency of "
            "the middle location",
        ),
        tags={"stochastic", "stable", "autonomous", "hybrid", "python_only"},
        source=_source("Sec. V-B (unnumbered equations), Fig. 5"),
        setup={
            "X0_source": "(1, 1) in the middle location (Sec. V-B)",
            "start_location": LOCATIONS // 2,
            "alphas": tuple(ALPHAS),
            "probability": 0.1,
        },
        # read off Fig. 7 (about 0.02)
        reported={f"level_alpha_{a}": v for a, v in ALPHAS.items()},
        notes=(
            "The state stacks one block of two entries per location; only the block of the "
            "current location is not zero (eq. (46)).",
        ),
    )
