"""P8 ``pendulum_zamani`` and P9 ``dc_motor_zamani``: a pendulum and a DC motor with Brownian noise
that grows with the state.

Source: Zamani, Mohajerin Esfahani, Majumdar, Abate and Lygeros [zamani2014symbolic], Sec. VI. In
the notation of ddma both are :math:`dx = f(x, u)\\,dt + \\sum_i F_i x\\,dB_i`.

- P8, eq. (VI.1): angle and angular velocity of a pendulum,
  :math:`f_2 = -(g/l) \\sin x_1 - (k/m) x_2 + u / (m l^2)`, one Brownian motion on both states;
- P9, eq. (VI.2): angular velocity and current of a DC motor, linear, one Brownian motion per state.
"""

import numpy as np

from ..core.geometry.sets import Box
from ..core.system.stochastic_ct import JumpDiffusionSystem, LinearJumpDiffusion
from ._record import Benchmark, Source, Specification

# ---------------------------------------------------------------- P8, eq. (VI.1)
GRAVITY, LENGTH, MASS, FRICTION = 9.8, 0.5, 0.6, 2.0
PENDULUM_NOISE = 0.03

# ---------------------------------------------------------------- P9, eq. (VI.2)
DAMPING, INERTIA, FORCE, INDUCTANCE, RESISTANCE = 1e-4, 25e-5, 5e-2, 3e-4, 0.5
MOTOR_NOISE = 0.15


def _whole(n: int) -> Box:
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def _source(where: str) -> Source:
    return Source(
        "zamani2014symbolic",
        where,
        "read in the author's copy of the published paper and in arXiv 1302.3868v1",
    )


def pendulum_drift(X, U, W=None):
    """The drift of eq. (VI.1), rows of states and inputs."""
    acceleration = (
        -GRAVITY / LENGTH * np.sin(X[:, 0])
        - FRICTION / MASS * X[:, 1]
        + U[:, 0] / (MASS * LENGTH**2)
    )
    return np.stack([X[:, 1], acceleration], axis=1)


def pendulum_diffusion(X, U, W=None):
    """The noise matrix of eq. (VI.1), one column."""
    return PENDULUM_NOISE * X[:, :, None]


def pendulum_jacobian(angle: float) -> tuple:
    """Bounds on the Jacobian of the drift for :math:`|x_1| \\le` ``angle`` (at most
    :math:`\\pi`)."""
    if not 0 < angle <= np.pi:
        raise ValueError("the angle must lie in (0, pi]")
    lo = np.array([[0.0, 1.0], [-GRAVITY / LENGTH, -FRICTION / MASS]])
    hi = lo.copy()
    hi[1, 0] = -GRAVITY / LENGTH * np.cos(angle)
    return lo, hi


def benchmark_pendulum() -> Benchmark:
    """The first case study of [zamani2014symbolic]."""
    start = Box(np.zeros(2), np.zeros(2))
    U = Box([-1.5], [1.5])
    system = JumpDiffusionSystem(
        pendulum_drift,
        _whole(2),
        U,
        pendulum_diffusion,
        1,
        initial=start,
        name="random pendulum",
        state_names=("angle", "angular velocity"),
    )
    return Benchmark(
        id="pendulum_zamani",
        catalogue_id="P8",
        title="Pendulum with noise that grows with the state",
        system=system,
        sets={"X": system.state_space, "U": U, "X0": start, "X_eval": Box([-1, -1], [1, 1])},
        spec=Specification(
            "ltl",
            {"W1": Box([0.48, -1.0], [0.58, 1.0]), "W2": Box([-0.58, -1.0], [-0.48, 1.0])},
            formula="F G W1 & F (W1 & F W2)",
            description="visit W1, then W2, then return to W1 and stay",
        ),
        tags={"stochastic", "control", "continuous_time", "stable", "python_only"},
        source=_source("Sec. VI-A, eq. (VI.1)"),
        setup={
            "X0_source": "the origin (Sec. VI-A)",
            "tau": 3.0,
            "inputs": np.linspace(-1.5, 1.5, 7),
            "domain": Box([-1.0, -1.0], [1.0, 1.0]),
            "M": np.array([[1.5, 0.3], [0.3, 1.5]]),
            "spacing": 0.0033,
        },
        reported={
            "kappa": 0.7691,
            "n_states": 370881,
            "precision": 0.085,
            "smallest_precision": {"Thm. 5.3": 0.0778, "Thm. 5.1": 0.4848},
            "probability_all": {"27 s, 0.31": 0.70, "15 s, 0.5": 0.92},
            "probability_single": {"0.28": 0.70, "0.6": 0.86},
        },
        notes=(
            "With the printed parameters the printed matrix M gives no decay: the average gap of "
            "two runs can grow at the rate 15.3 (see R-0109). The values are entered as printed.",
        ),
    )


def benchmark_dc_motor() -> Benchmark:
    """The second case study of [zamani2014symbolic]."""
    A = np.array(
        [[-DAMPING / INERTIA, FORCE / INERTIA], [-FORCE / INDUCTANCE, -RESISTANCE / INDUCTANCE]]
    )
    F = np.zeros((2, 2, 2))
    F[0, 0, 0] = F[1, 1, 1] = MOTOR_NOISE
    start = Box([-5.0, 0.0], [-5.0, 0.0])
    U = Box([-0.5], [0.5])
    system = LinearJumpDiffusion(
        A=A,
        B=np.array([[0.0], [1.0 / INDUCTANCE]]),
        F=F,
        state_space=_whole(2),
        input_space=U,
        initial=start,
        name="random DC motor",
        state_names=("angular velocity", "current"),
    )
    return Benchmark(
        id="dc_motor_zamani",
        catalogue_id="P9",
        title="DC motor with noise that grows with the state",
        system=system,
        sets={"X": system.state_space, "U": U, "X0": start, "X_eval": Box([-5, -5], [5, 5])},
        spec=Specification(
            "ltl",
            {"goal": Box([4.5, -0.25], [5.0, 0.25]), "limits": Box([-5.0, -0.25], [5.0, 0.25])},
            formula="F G goal & G limits",
            description="reach the goal (W in the source) and stay there, with the current within "
            "[-0.25, 0.25] (Z in the source) all the time",
        ),
        tags={"stochastic", "control", "continuous_time", "linear", "stable", "python_only"},
        source=_source("Sec. VI-B, eq. (VI.2)"),
        setup={
            "X0_source": "(-5, 0) (Sec. VI-B)",
            "tau": 0.01,
            "inputs": np.linspace(-0.5, 0.5, 11),
            "domain": Box([-5.0, -5.0], [5.0, 5.0]),
            "M": np.array([[1.2201, 0.2224], [0.2224, 1.2248]]),
            "spacing": 0.01,
        },
        reported={
            "kappa": 40.0,
            "n_states": 1002001,
            "precision": 1.0,
            "probability_all": {"1 s, 1": 0.70},
        },
    )
