"""Building automation system with 7 temperatures (ARCH-COMP stochastic category, CS2BAS),
as a deterministic control benchmark for model reduction.

Model [abate2018archcomp] (Sec. 2.2.3, Eqs. (10)-(11), from the model library
[cauchi2018benchmarks]): sampling time 15 minutes, states :math:`x = (T_{z1}, T_{z2},
T_{w5}, T_{w6}, T_{w2}, T_{w3}, T_{w7})` (two zone temperatures and five wall temperatures,
°C), one input :math:`u = T_{sa}` (supply air temperature), six disturbances
:math:`w = (T_{out}, T_{hall}, CO_{2,1}, CO_{2,2}, T_{rw,r1}, T_{rw,r2})`, output
:math:`y = T_{z1}`:

.. math:: x_{k+1} = A x_k + B u_k + B_w w_k + Q, \\qquad y_k = x_{k,1}.

The report keeps the matrix values in the ARCH repository. ddma takes them from
ArchCompStochasticModels.jl [mathiesen2025archcompstochasticmodels]
(``src/benchmarks/building_automation_system.jl``, ``cs2_bas``; MIT licence), the package
behind the ARCH-COMP25 report [abate2025archcomp], which prints them "truncated to four
places" (A, B, Q) and points to that package for full precision (B_w has full precision
there). The specification and sets are those of the ARCH-COMP25 report, Sec. 5.3.2
(IntervalMDP.jl, CS2): keep :math:`|T_{z1} - 20| \\le 0.5` for 6 steps (1.5 h), inputs in
[15, 22], region of interest :math:`[19.5, 20.5] \\times [19, 22] \\times [18, 22]^5`,
disturbance mean :math:`\\mu = (9, 15, 500, 500, 35, 35)` and covariance
:math:`\\Sigma = \\mathrm{diag}(1, 1, 100, 100, 5, 5)`.

**Deterministic version (decided by Anas, 2026-12-08).** The source's disturbance is
Gaussian and the source asks for the largest probability of safety. ddma's methods are
worst-case, so the entry bounds the disturbance by a box of mean :math:`\\pm` one standard
deviation, :math:`w \\in [\\mu - \\sigma, \\mu + \\sigma]` with
:math:`\\sigma = \\sqrt{\\mathrm{diag}\\,\\Sigma} = (1, 1, 10, 10, \\sqrt 5, \\sqrt 5)`, and
asks for a controller that keeps the output safe for **every** disturbance sequence in the
box (the source's probabilities are not comparable). The ARCH-COMP18 report writes the CO2
and return-water noises as :math:`N(\\mu = 500, \\sigma = 100)` and
:math:`N(\\mu = 35, \\sigma = 5)` and calls :math:`\\sigma` a variance; the model library's
simulation code draws them with standard deviation 100 and 5. ddma follows the
ARCH-COMP25 covariance (standard deviation 10 and :math:`\\sqrt 5`); with the other reading
the box is wider in those four components (``setup["sigma_reading"]``).

The initial set ``X0`` is the region of interest. The controller reads the initial state;
whether it measures the state afterwards is up to the method (the reduced-model controllers
of :mod:`ddma.methods.reduced_control` do not).
"""

from __future__ import annotations

import numpy as np

from ..core.geometry.sets import Box
from ..core.system.statespace import LinearSystem
from ..core.system.timedomain import DiscreteTime
from ._record import Benchmark, Source, Specification, register_spec_kind

OUTPUT_SAFETY_CONTROL = register_spec_kind(
    "output_safety_control",
    'choose the inputs (values in sets["U"]) so that the output stays in sets["safe_output"] '
    "at every step up to the specification's horizon, for every disturbance sequence with "
    'values in sets["W"], from as many initial states of sets["X0"] as possible',
)

#: sampling period (seconds; 15 minutes)
PERIOD = 900.0
#: horizon: 6 steps (1.5 hours)
HORIZON = 6 * PERIOD

# ArchCompStochasticModels.jl, cs2_bas (MIT licence, (c) 2025 Frederik Baymler Mathiesen and
# contributors); A, B, Q truncated to four places as printed in the ARCH-COMP25 report
A = np.array(
    [
        [0.9678, 0.0, 0.0036, 0.0, 0.0036, 0.0, 0.0036],
        [0.0, 0.9682, 0.0, 0.0034, 0.0, 0.0034, 0.0034],
        [0.0106, 0.0, 0.9494, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0097, 0.0, 0.9523, 0.0, 0.0, 0.0],
        [0.0106, 0.0, 0.0, 0.0, 0.9494, 0.0, 0.0],
        [0.0, 0.0097, 0.0, 0.0, 0.0, 0.9523, 0.0],
        [0.0106, 0.0097, 0.0, 0.0, 0.0, 0.0, 0.9794],
    ]
)
B = np.array([[0.0195], [0.0200], [0.0], [0.0], [0.0], [0.0], [0.0]])
BW = np.zeros((7, 6))
BW[0, 2] = 1.93809268727258e-05
BW[0, 4] = 0.00194098374232017
BW[1, 3] = 5.77690735355876e-07
BW[1, 5] = 0.00149272446097720
BW[2, 0] = 0.0458702172680378
BW[3, 0] = 0.0424838359439877
BW[4, 1] = 0.0397464228657784
BW[5, 1] = 0.0377149901840099
Q = np.array([0.0493, -0.0055, 0.0387, 0.0189, 0.011, 0.0108, 0.0109])
MU = np.array([9.0, 15.0, 500.0, 500.0, 35.0, 35.0])
VARIANCE = np.array([1.0, 1.0, 100.0, 100.0, 5.0, 5.0])

STATE_NAMES = ("T_z1", "T_z2", "T_w5", "T_w6", "T_w2", "T_w3", "T_w7")
DISTURBANCE_NAMES = ("T_out", "T_hall", "CO2_1", "CO2_2", "T_rw_r1", "T_rw_r2")


def disturbance_box(n_std: float = 1.0) -> Box:
    """The box :math:`\\mu \\pm` ``n_std`` standard deviations (ARCH-COMP25 covariance)."""
    s = np.sqrt(VARIANCE)
    return Box(MU - n_std * s, MU + n_std * s)


def system(n_std: float = 1.0) -> LinearSystem:
    """The 7-state building model with the disturbance box of :func:`disturbance_box`."""
    X0 = Box([19.5, 19.0] + [18.0] * 5, [20.5, 22.0] + [22.0] * 5)
    return LinearSystem(
        A=A,
        B=B,
        E=BW,
        c=Q,
        C=np.eye(7)[:1],
        state_space=Box(np.full(7, -np.inf), np.full(7, np.inf)),
        input_space=Box([15.0], [22.0]),
        disturbance=disturbance_box(n_std),
        initial=X0,
        time=DiscreteTime(period=PERIOD),
        name="building automation system, 7 states (ARCH-COMP CS2BAS)",
        state_names=STATE_NAMES,
        input_names=("T_sa",),
        disturbance_names=DISTURBANCE_NAMES,
    )


#: reading error of the variants read with an error (degrees C, every temperature; ddma's
#: choice, batch H2 of the comparison, 2026-12-18: the size of a good room sensor's error)
READ_ERROR = 0.1


def _entry(
    n_std: float, eid: str, decided: str, steps: int = 6, read_error: float | None = None
) -> Benchmark:
    s = system(n_std)
    hours = steps * PERIOD / 3600.0
    sets = {"X0": s.initial, "U": s.input_space, "W": disturbance_box(n_std)}
    title = (
        f"Building automation system, 7 states, zone 1 within 20 +- 0.5 C for {steps} steps, "
        f"disturbance mean +- {n_std:g} std"
    )
    extra = {}
    notes = ()
    if read_error is not None:
        sets["V"] = Box(np.full(7, -read_error), np.full(7, read_error))
        title += f", every temperature read with an error of at most {read_error:g} C"
        extra = {
            "measured": f"every temperature at every step, with an error in V = [-{read_error:g}, "
            f"{read_error:g}]^7 (sets['V']), also at the start",
            "reading_error": "ddma's choice (batch H2 of the comparison, 2026-12-18; not in the "
            "source)",
        }
        notes = (
            "The controller reads every temperature with an error of at most "
            f"{read_error:g} C (ddma's choice, not in the source); the specification is on the "
            "true output.",
        )
    return Benchmark(
        id=eid,
        catalogue_id="ARCH-BAS7",
        title=title,
        system=s,
        sets=sets,
        spec=Specification(
            OUTPUT_SAFETY_CONTROL,
            {"safe_output": Box([19.5], [20.5])},
            description=f"|T_z1 - 20| <= 0.5 at steps 0..{steps} ({hours:g} h), every "
            "disturbance in the box",
            horizon=steps * PERIOD,
        ),
        tags={"linear", "control", "stable", "disturbance", "python_only"},
        source=Source(
            "abate2018archcomp",
            "Sec. 2.2.3, eqs. (10)-(11) (CS2BAS); Sec. 2.2.4 (specification)",
            notes="model library [cauchi2018benchmarks]; matrices from "
            "[mathiesen2025archcompstochasticmodels] (cs2_bas); region, inputs, horizon and "
            "noise covariance from [abate2025archcomp], Sec. 5.3.2 (IntervalMDP.jl, CS2)",
        ),
        setup={
            "sigma_reading": "ARCH-COMP25 covariance diag(1, 1, 100, 100, 5, 5): std (1, 1, "
            "10, 10, sqrt 5, sqrt 5); the model library's code draws CO2 and return water "
            "with std 100 and 5",
            "disturbance_box": f"mean +- {n_std:g} std ({decided})",
            "n_std": n_std,
            "steps": steps,
            "measured": "the initial state; afterwards up to the method",
            "X0_source": "abate2025archcomp, Sec. 5.3.2 (region of interest of CS2)",
            **extra,
        },
        reported={"source_problem": "stochastic, maximise the probability of safety"},
        status="verified",
        notes=(
            "Deterministic version of a stochastic benchmark: the disturbance is bounded by "
            f"mean +- {n_std:g} std and must be rejected in the worst case; the source's "
            "probabilities "
            "are not comparable.",
            "A, B and Q are truncated to four places in the source (as printed in the "
            "ARCH-COMP25 report).",
            *notes,
        ),
    )


def benchmark_bas7_control() -> Benchmark:
    """CS2BAS as a deterministic control problem: keep :math:`T_{z1} \\in [19.5, 20.5]` for 6
    steps against every disturbance in mean :math:`\\pm` 1 standard deviation."""
    return _entry(1.0, "bas7_control", "Anas, 2026-12-08")


def benchmark_bas7_control_2std() -> Benchmark:
    """The same with the disturbance box mean :math:`\\pm` 2 standard deviations (harder)."""
    return _entry(2.0, "bas7_control_2std", "harder variant, Anas, 2026-12-08")


def benchmark_bas7_control_12h_3std() -> Benchmark:
    """Longer and harder variant (not in the source; chosen in ddma to separate controllers that
    measure the plant from controllers that do not): 48 steps (12 h) against every disturbance
    in mean :math:`\\pm` 3 standard deviations. No input plan fixed at the start keeps the
    output safe here from the test points of ``X0``; feedback on the measured state does
    (comparison of 2026-12-08, thread "Design measured controllers via reduced models")."""
    return _entry(3.0, "bas7_control_12h_3std", "variant chosen in ddma, 2026-12-08", steps=48)


def benchmark_bas7_control_read() -> Benchmark:
    """:func:`benchmark_bas7_control` with every temperature read with an error of at most
    :data:`READ_ERROR` (sets["V"]; ddma's choice): the shared entry of controllers that read
    the state with an error (batch H2 of the comparison)."""
    return _entry(1.0, "bas7_control_read", "Anas, 2026-12-08", read_error=READ_ERROR)


def benchmark_bas7_control_12h_3std_read() -> Benchmark:
    """:func:`benchmark_bas7_control_12h_3std` with every temperature read with an error of at
    most :data:`READ_ERROR` (ddma's choice): the entry where measuring matters."""
    return _entry(
        3.0,
        "bas7_control_12h_3std_read",
        "variant chosen in ddma, 2026-12-08",
        steps=48,
        read_error=READ_ERROR,
    )


ENTRIES = {
    "bas7_control": benchmark_bas7_control,
    "bas7_control_2std": benchmark_bas7_control_2std,
    "bas7_control_12h_3std": benchmark_bas7_control_12h_3std,
    "bas7_control_read": benchmark_bas7_control_read,
    "bas7_control_12h_3std_read": benchmark_bas7_control_12h_3std_read,
}
