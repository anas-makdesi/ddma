"""C3 ``dc_motor_pola``: DC motor with a load-torque disturbance, sampled every 5 s.

Source: Pola and Tabuada [pola2009symbolic], Section 6 (read in the arXiv version
0707.4205). The state is :math:`x = (i, \\omega)` (armature current, angular speed) and

.. math::

    \\dot x = \\begin{bmatrix} -\\frac{R}{L} & -\\frac{k_b k_m}{L} \\\\ \\frac{1}{J} &
    -\\frac{k_f}{J} \\end{bmatrix} x + \\begin{bmatrix} \\frac{k_m}{L} \\\\ 0
    \\end{bmatrix} u + \\begin{bmatrix} 0 \\\\ \\frac{1}{J} \\end{bmatrix} v,

with :math:`R = 2`, :math:`L = 0.5`, :math:`k_b = k_m = 0.1`, :math:`k_f = 0.2`,
:math:`J = 0.4` (as printed; the source's model has the off-diagonal entries this way),
:math:`X = [0, 0.6]^2`, :math:`U = [0.3, 0.7]`, :math:`V = [-0.02, 0.02]` (the load
torque, ddma's disturbance :math:`w`), sampling period :math:`\\tau = 5`.

The source's problem (6.2) asks for :math:`x(5) \\in [0, 0.6] \\times [0.1, 0.6]` after one
period; ``reproductions/sicon2009_pola.py`` shows that no controller can do it from
:math:`x = 0` (the largest :math:`x_2(5)` against :math:`v = -0.02` is 0.0657). This entry
asks instead to keep the state in :math:`S = [0, 0.6] \\times [0.05, 0.6]` at every sampling
instant: the threshold 0.05 is ddma's choice (the reproduction's feasible variant), and
safety for ever (not one period) is ddma's choice too, so that every safety method of the
comparison runs on the source's system. Batch H3 of the comparison (2026-12-18).

The harness samples the entry exactly (:func:`sample_exact`: zero-order hold for the input
and the disturbance, matrix exponential), so the sampled system is a discrete-time
:class:`~ddma.core.LinearSystem`. The source's relation allows any measurable disturbance
over a period; the sampled entry holds it constant, a subset.
"""

import numpy as np

from ..core.geometry.sets import Box
from ..core.system.statespace import LinearSystem
from ..core.system.timedomain import ContinuousTime, DiscreteTime, SampledFrom
from ._record import Benchmark, Source, Specification

R, L, KB, KM, KF, J = 2.0, 0.5, 0.1, 0.1, 0.2, 0.4
A = np.array([[-R / L, -KB * KM / L], [1 / J, -KF / J]])
B = np.array([[KM / L], [0.0]])
E = np.array([[0.0], [1 / J]])  # G in the source
TAU = 5.0
X = Box([0.0, 0.0], [0.6, 0.6])
U = Box([0.3], [0.7])
W = Box([-0.02], [0.02])
SAFE = Box([0.0, 0.05], [0.6, 0.6])


def sample_exact(system, tau: float):
    """Exact zero-order-hold sampling of the motor (input and disturbance held constant over
    a period; :func:`ddma.benchmarks.arch_linear.zoh` on :math:`[B, E]`)."""
    from .arch_linear import zoh

    Ad, BE = zoh(np.asarray(system.A, float), np.hstack([system.B, system.E]), tau)
    m = system.B.shape[1]
    return LinearSystem(
        A=Ad,
        B=BE[:, :m],
        E=BE[:, m:],
        disturbance=system.disturbance,
        state_space=system.state_space,
        input_space=system.input_space,
        time=DiscreteTime(
            period=tau,
            sampled_from=SampledFrom(
                "exact", "zero-order hold, matrix exponential", disturbance="constant"
            ),
        ),
        state_names=("i", "omega"),
        input_names=("u",),
        disturbance_names=("v",),
        name=f"DC motor (exact ZOH, {tau:g} s)",
    )


def benchmark() -> Benchmark:
    """The DC motor of [pola2009symbolic], Section 6, as a safety problem."""
    return Benchmark(
        id="dc_motor_pola",
        catalogue_id="C3",
        title="DC motor with load-torque disturbance (continuous time, sampled every 5 s)",
        system=LinearSystem(
            A,
            B,
            E=E,
            disturbance=W,
            state_space=X,
            input_space=U,
            time=ContinuousTime(),
            state_names=("i", "omega"),
            input_names=("u",),
            disturbance_names=("v",),
            name="DC motor",
        ),
        sets={"X": X, "U": U},
        spec=Specification(
            "safety",
            {"safe": SAFE},
            description="keep x in [0, 0.6] x [0.05, 0.6] at every sampling instant (ddma's "
            "variant of the source's one-period problem (6.2), which no controller solves)",
        ),
        tags={"linear", "continuous_time", "bounded_noise"},
        source=Source(
            "pola2009symbolic",
            "Section 6, eq. (6.1) (model), sets before (6.2)",
            "read in arXiv 0707.4205; safe set and horizon are ddma's choices",
        ),
        setup={
            "parameters": {"R": R, "L": L, "k_b": KB, "k_m": KM, "k_f": KF, "J": J},
            "tau": TAU,
            "source_problem": "x(5) in [0, 0.6] x [0.1, 0.6] (6.2): infeasible from x = 0",
        },
        reported={},
        status="verified",
        notes=(
            "Read in the arXiv version 0707.4205 of the paper, not the SIAM version.",
            "The safe set (x_2 >= 0.05, not 0.1) and safety for ever are ddma's choices; "
            "the source asks for the target after one period.",
            "The source prints no number for this problem; ||e^(5A)|| = 0.1317 (infinity "
            "norm, ddma's value from reproductions/sicon2009_pola.py) makes (5.5) hold.",
        ),
    )
