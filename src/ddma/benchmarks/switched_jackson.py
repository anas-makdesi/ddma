"""P10 ``random_switched_jackson``: a nonlinear planar system with four modes and Gaussian noise.

Source of the dynamics: Jackson, Laurenti, Frew and Lahijanian [jackson2021strategy], Sec. 6.3,

.. math::

    x^+ = x + g_u(x) + v, \\qquad
    g_{1,2}(x) = \\begin{bmatrix} \\pm 0.5 + 0.2 \\sin x_2 \\\\ 0.4 \\cos x_1 \\end{bmatrix}, \\quad
    g_{3,4}(x) = \\begin{bmatrix} 0.4 \\cos x_2 \\\\ \\pm 0.5 + 0.2 \\sin x_1 \\end{bmatrix},

on :math:`[-2, 2]^2`. Adams, Lahijanian and Laurenti [adams2022formal] train one network per mode
on data of this system (Experiment 2) and use larger noise; the sets are read from the lines of
their Fig. 4(a). The networks are not published, so the record holds the system itself.
"""

import numpy as np

from ..core.geometry.sets import Box, FiniteSet
from ..core.system.noise import GaussianNoise
from ..core.system.statespace import DiscreteTimeSystem
from ..core.system.stochastic import StochasticSystem
from ._record import Benchmark, Source, Specification
from .random_linear import PROBABILISTIC

X = Box([-2.0, -2.0], [2.0, 2.0])
STD = 0.2  # see the notes of the record
#: Fig. 4(a) of [adams2022formal]: name -> boxes
SETS = {
    "o": [
        Box([-1.75, -0.75], [-1.25, 1.0]),
        Box([-1.0, -1.25], [-0.5, -0.75]),
        Box([0.75, 0.75], [1.75, 1.75]),
        Box([0.75, -0.5], [1.0, 0.5]),
        Box([0.5, -1.75], [1.25, -1.25]),
    ],
    "d1": [
        Box([-1.25, 1.0], [0.0, 2.0]),
        Box([1.25, -1.75], [2.0, 0.0]),
        Box([-1.75, -2.0], [0.0, -1.5]),
    ],
    "d2": [Box([-0.75, -0.75], [0.75, 0.75])],
}
#: mode -> (the state that moves by +-0.5, its sign)
_MOVES = ((0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0))


def step(x, u, w=None):
    """:math:`x + g_u(x)` for rows of states and modes 1 to 4."""
    mode = np.asarray(u)[:, 0].astype(int) - 1
    axis, sign = (np.array(v)[mode] for v in zip(*_MOVES))
    first = np.where(axis == 0, 0.5 * sign + 0.2 * np.sin(x[:, 1]), 0.4 * np.cos(x[:, 1]))
    second = np.where(axis == 0, 0.4 * np.cos(x[:, 0]), 0.5 * sign + 0.2 * np.sin(x[:, 0]))
    return x + np.stack([first, second], axis=1)


def _range(f, tops, lo, hi):
    """Range of a sine or cosine over intervals inside [-pi, pi]; ``tops``: where it is 1 or -1."""
    a, b = f(lo), f(hi)
    low, high = np.minimum(a, b), np.maximum(a, b)
    for at in tops:
        hit = (lo <= at) & (at <= hi)
        low, high = (
            np.where(hit, np.minimum(low, f(at)), low),
            np.where(hit, np.maximum(high, f(at)), high),
        )
    return low, high


def step_box(x_lo, x_hi, u_lo, u_hi):
    """Smallest box around :math:`x + g_u(x)` over a box of states inside :math:`[-\\pi, \\pi]^2`,
    for one mode per row: each component is :math:`x_i` plus a function of the other state."""
    if np.any(u_lo != u_hi):
        raise ValueError("the box of the successors needs one mode per row")
    if np.any(x_lo < -np.pi) or np.any(x_hi > np.pi):
        raise ValueError("the box formula holds inside [-pi, pi]^2")
    mode = u_lo[:, 0].astype(int) - 1
    axis, sign = (np.array(v)[mode] for v in zip(*_MOVES))
    lo, hi = x_lo.copy(), x_hi.copy()
    for i in (0, 1):
        s = _range(np.sin, (-np.pi / 2, np.pi / 2), x_lo[:, 1 - i], x_hi[:, 1 - i])
        c = _range(np.cos, (0.0,), x_lo[:, 1 - i], x_hi[:, 1 - i])
        lo[:, i] += np.where(axis == i, 0.5 * sign + 0.2 * s[0], 0.4 * c[0])
        hi[:, i] += np.where(axis == i, 0.5 * sign + 0.2 * s[1], 0.4 * c[1])
    return lo, hi


def benchmark() -> Benchmark:
    """The system behind Experiment 2 of [adams2022formal]."""
    nominal = DiscreteTimeSystem(
        step, X, FiniteSet([[1.0], [2.0], [3.0], [4.0]]),
        name="four modes", state_names=("x1", "x2"), input_names=("mode",),
    )  # fmt: skip
    noise = GaussianNoise(0.0, std=np.full(2, STD))
    named = {f"{k}{'_' * k[-1].isdigit()}{i + 1}": b for k, v in SETS.items()
             for i, b in enumerate(v)}  # fmt: skip
    return Benchmark(
        id="random_switched_jackson",
        catalogue_id="P10",
        title="Planar nonlinear system with four modes and Gaussian noise",
        system=StochasticSystem.from_nominal(nominal, noise, nominal_box=step_box),
        sets={"X": X, "U": nominal.input_space},
        spec=Specification(
            PROBABILISTIC,
            named,
            formula="G !o & F d1 & F d2",
            description="the largest probability that some prefix of the run satisfies the LTLf "
            "formula inside X; o, d1 and d2 are the unions of o1 to o5, d1_1 to d1_3 and d2_1",
        ),
        tags={"stochastic", "synthesis", "switched", "python_only"},
        source=Source(
            "jackson2021strategy",
            "Sec. 6.3 (dynamics, unnumbered equations); adams2022formal, Fig. 4(a) (sets), "
            "Table I (noise)",
            "read in arXiv 2104.02172 and arXiv 2203.05903",
        ),
        setup={"partition": (32, 32)},
        reported={"states": 1500},
        notes=(
            "Table I of adams2022formal gives 0.2 I as covariance; its Fig. 4(a) is above what any "
            "controller can reach on this system with that noise, and fits a "
            "standard deviation of 0.2, which is used here (reproductions/lcss2022_adams.py).",
            "jackson2021strategy has its own, much smaller noise.",
        ),
    )
