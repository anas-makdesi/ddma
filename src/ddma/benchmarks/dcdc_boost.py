"""C1 ``dcdc_boost``: switched boost DC-DC converter.

Source: Girard, Pola, Tabuada [girard2010approximately], Section 5.1 (read in the arXiv
version 0807.5022). The state is :math:`x = (i_l, v_c)`, and
:math:`\\dot x = A_p x + b` for the mode :math:`p \\in \\{1, 2\\}`, with

.. math::

    A_1 = \\begin{bmatrix} -\\frac{r_l}{x_l} & 0 \\\\ 0 & -\\frac{1}{x_c}\\frac{1}{r_0 + r_c}
    \\end{bmatrix}, \\quad
    A_2 = \\begin{bmatrix} -\\frac{1}{x_l}\\left(r_l + \\frac{r_0 r_c}{r_0 + r_c}\\right) &
    -\\frac{1}{x_l}\\frac{r_0}{r_0 + r_c} \\\\ \\frac{1}{x_c}\\frac{r_0}{r_0 + r_c} &
    -\\frac{1}{x_c}\\frac{1}{r_0 + r_c} \\end{bmatrix}, \\quad
    b = \\begin{bmatrix} \\frac{v_s}{x_l} \\\\ 0 \\end{bmatrix},

:math:`x_c = 70`, :math:`x_l = 3`, :math:`r_c = 0.005`, :math:`r_l = 0.05`, :math:`r_0 = 1`,
:math:`v_s = 1` (per unit), sampling period :math:`\\tau = 0.5`. As in the source's
computations, the entry uses the rescaled state :math:`(i_l, 5 v_c)`, in which the
off-diagonal entries of :math:`A_2` become :math:`a_{12}/5` and :math:`5 a_{21}`. The
specification is safety in :math:`[1.3, 1.7] \\times [5.7, 5.8]` (rescaled coordinates).
SCOTS [rungger2016scots] and Dionysos [calbert2024dionysos] use the same model with the safe
set :math:`[1.15, 1.55] \\times [5.45, 5.85]`. Reproduction: ``reproductions/tac2010_girard.py``.

The entry's system takes the mode as a finite input (values 1 and 2), so that methods for
point systems with finite inputs run on it; :func:`switched_system` gives the same dynamics as
a core :class:`~ddma.core.SwitchedSystem` with two affine modes (named ``"1"`` and ``"2"``,
numbered 0 and 1), which is what :meth:`ddma.core.SwitchedSystem.from_inputs` reads from the
entry.
"""

import numpy as np

from ..core.system.modes import SwitchedSystem
from ..core.system.statespace import ContinuousTimeSystem, LinearSystem
from ..core.system.timedomain import ContinuousTime
from ._record import Benchmark, Box, FiniteSet, Source, Specification

XC, XL, RC, RL, R0, VS = 70.0, 3.0, 0.005, 0.05, 1.0, 1.0
TAU = 0.5
SCALE = np.diag([1.0, 5.0])  # rescaled state (i_l, 5 v_c)

_A1 = np.array([[-RL / XL, 0.0], [0.0, -1.0 / XC / (R0 + RC)]])
_A2 = np.array(
    [
        [-(RL + R0 * RC / (R0 + RC)) / XL, -R0 / (R0 + RC) / XL],
        [R0 / (R0 + RC) / XC, -1.0 / XC / (R0 + RC)],
    ]
)
_B = np.array([VS / XL, 0.0])
# matrices in the rescaled coordinates: A' = S A S^-1, b' = S b
A1 = SCALE @ _A1 @ np.linalg.inv(SCALE)
A2 = SCALE @ _A2 @ np.linalg.inv(SCALE)
B = SCALE @ _B


def dynamics(x, u, w):
    """Vector field :math:`A_p x + b` in the rescaled state, ``u[:, 0]`` the mode 1 or 2."""
    mode = u[:, 0]
    if not np.all((mode == 1) | (mode == 2)):
        raise ValueError("the mode u must be 1 or 2")
    mode2 = (mode == 2)[:, None]
    return np.where(mode2, x @ A2.T, x @ A1.T) + B


def switched_system(state_space=None) -> SwitchedSystem:
    """The converter as a core switched system: modes ``"1"`` and ``"2"``, each the affine
    system :math:`\\dot x = A_p x + b` (no other input) on ``state_space`` (default the
    safe set, as the entry), the controller choosing the mode."""
    X = Box([1.3, 5.7], [1.7, 5.8]) if state_space is None else state_space
    none = Box(np.zeros(0), np.zeros(0))
    modes = tuple(
        LinearSystem(
            A=A,
            B=np.zeros((2, 0)),
            c=B,
            state_space=X,
            input_space=none,
            time=ContinuousTime(),
            name=f"mode {p}",
        )  # fmt: skip
        for p, A in (("1", A1), ("2", A2))
    )
    return SwitchedSystem(("1", "2"), modes, name="boost DC-DC converter")


def benchmark() -> Benchmark:
    """The boost DC-DC converter of [girard2010approximately]."""
    safe = Box([1.3, 5.7], [1.7, 5.8])
    return Benchmark(
        id="dcdc_boost",
        catalogue_id="C1",
        title="Switched boost DC-DC converter",
        system=ContinuousTimeSystem(
            dynamics,
            safe,
            FiniteSet([[1.0], [2.0]]),
            state_names=("i_l", "5 v_c"),
            input_names=("mode",),
        ),
        sets={"X": safe, "U": FiniteSet([[1.0], [2.0]])},
        spec=Specification(
            "safety",
            {"safe": safe},
            description="keep the state in [1.3, 1.7] x [5.7, 5.8] (rescaled coordinates); the "
            "guarantee for the switched system is this set enlarged by the precision epsilon",
        ),
        tags={"linear", "switched", "incrementally_stable", "continuous_time"},
        source=Source(
            "girard2010approximately",
            "Section 5.1, unnumbered equations",
            "read in arXiv 0807.5022; also [rungger2016scots], [calbert2024dionysos], "
            "[kazemi2024datadriven] with other sets",
        ),
        setup={
            "parameters": {"x_c": XC, "x_l": XL, "r_c": RC, "r_l": RL, "r_0": R0, "v_s": VS},
            "tau": TAU,
            "lyapunov_M": [[1.0224, 0.0084], [0.0084, 1.0031]],
            "eta_bound": "eta <= epsilon / 145",
        },
        reported={"kappa": 0.014, "states_eta_1_over_4000_sqrt2": 642001},
        status="verified",
        notes=(
            "Read in the arXiv version 0807.5022 of the paper, not the TAC version.",
            "The state set X is the safe set; the paper states no larger domain.",
            "The paper does not say in which coordinates the safe set is given; the values "
            "5.7 to 5.8 fit 5 v_c (the mode-2 equilibrium has v_c near 0.95), not v_c.",
            "Kazemi et al. [kazemi2024datadriven] use a reach-and-stay variant on "
            "X = [0.65, 1.65] x [4.95, 5.95] (not part of this entry).",
        ),
    )
