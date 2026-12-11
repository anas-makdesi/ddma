"""Large linear verification instances of ARCH-COMP (building, ISS), for model reduction.

Models: the building model (48 states, 1 input, 1 output) and component 1r of the
International Space Station (270 states, 3 inputs, 3 outputs), as proposed as verification
benchmarks by [tran2016largescale] (Tables 2.1-2.2) from the SLICOT collection
[chahlaoui2002collection] (data: BSD-3-Clause, ``data/LICENSE-SLICOT``). Specifications:
the ARCH-COMP 2018 category report on linear continuous dynamics [althoff2018archcomp]
(building: BLDF01 with BDS01/BDU01; ISS: ISSF01 with ISS01/ISU01), which states for
each instance whether it is expected to hold. The initial sets and input boxes are those of
[tran2016largescale], Table 2.2 (also [tran2017order], Table 3).

All four instances are the "F" variants of the report: the inputs may vary arbitrarily in
time inside the box. The task is verification: decide whether the output stays in the safe
box over the horizon :math:`[0, 20]` s for every initial state and every input signal
(spec kind ``"output_safety"``).

The harness samples the entries exactly (zero-order hold, period ``setup["tau"]`` =
0.01 s) and checks the sampling instants only, with inputs held constant over a period.
That is a weaker question than the source's (any measurable input, all times); a violation
found at the instants is a violation of the source's instance, a proof at the instants is
not a proof of it. With 0.01 s the building's peak output at the instants is
0.004412266 (ddma), equal to the value JuliaReach's documentation prints for the same
discrete-time setting (``ReachabilityAnalysis.jl``, "Building" example, BLDF01 discrete,
:math:`\\delta = 0.01`), a cross-check of the model data.
"""

from __future__ import annotations

import os

import numpy as np

from ..core.sets import Box
from ..core.statespace import LinearSystem
from ..core.timedomain import ContinuousTime, DiscreteTime, SampledFrom
from ._record import Benchmark, Source, Specification, register_spec_kind

OUTPUT_SAFETY = register_spec_kind(
    "output_safety",
    'the output stays in sets["safe_output"] at every time up to the specification\'s horizon '
    "for every initial state in X0 and every input signal with values in U (verification: "
    "the inputs are not chosen)",
)

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
REPORT = "althoff2018archcomp"
PROPOSAL = "tran2016largescale"
TAU = 0.01
HORIZON = 20.0


def load(name: str):
    """``(A, B, C)`` of the SLICOT model ``name`` (``"building"``, ``"iss"`` or ``"pde"``),
    continuous time."""
    d = np.load(os.path.join(DATA, f"{name}.npz"))
    return d["A"], d["B"], d["C"]


def zoh(A, B, tau: float):
    """Exact zero-order-hold discretisation :math:`(e^{A\\tau}, \\int_0^\\tau e^{As} ds\\, B)`,
    from the exponential of the block matrix :math:`[[A, B], [0, 0]]` (Van Loan's identity,
    elementary)."""
    import scipy.linalg as la

    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = A, B
    E = la.expm(M * tau)
    return E[:n, :n], E[:n, n:]


def sample_exact(system, tau: float):
    """Exact zero-order-hold sampling of a continuous-time :class:`~ddma.core.LinearSystem`
    without disturbance (inputs held constant over a period)."""
    Ad, Bd = zoh(np.asarray(system.A, float), np.asarray(system.B, float), tau)
    return LinearSystem(
        A=Ad,
        B=Bd,
        C=system.C,
        D=system.D,
        state_space=system.state_space,
        input_space=system.input_space,
        initial=system.initial,
        time=DiscreteTime(
            period=tau,
            sampled_from=SampledFrom(
                "exact", "zero-order hold, matrix exponential", disturbance="none"
            ),
        ),
        name=f"{system.name} (exact ZOH, {tau} s)",
    )


def _system(name, X0, U, title):
    A, B, C = load(name)
    n = A.shape[0]
    return LinearSystem(
        A=A,
        B=B,
        C=C,
        state_space=Box(np.full(n, -np.inf), np.full(n, np.inf)),
        input_space=U,
        initial=X0,
        time=ContinuousTime(),
        name=title,
    )


def _building_sets():
    n = 48
    lo, hi = np.zeros(n), np.zeros(n)
    lo[:10], hi[:10] = 2e-4, 2.5e-4
    lo[24], hi[24] = -1e-4, 1e-4
    return Box(lo, hi), Box([0.8], [1.0])


def _iss_sets():
    n = 270
    return Box(np.full(n, -1e-4), np.full(n, 1e-4)), Box([0.0, 0.8, 0.9], [0.1, 1.0, 1.0])


_NOTES = (
    "Sampled exactly (zero-order hold) by the harness; checked at the sampling instants with "
    "inputs held constant over a period: weaker than the source's instance (see the module).",
    "Variant F of the report (time-varying inputs). The constant-input variants (BLDC01, "
    "ISSC01) are not entered yet.",
)


def _entry(eid, cat, title, name, sets, safe, expected, spec_id, report_place, notes=()):
    X0, U = sets
    system = _system(name, X0, U, title)
    p = np.asarray(system.C).shape[0]
    return Benchmark(
        id=eid,
        catalogue_id=cat,
        title=title,
        system=system,
        sets={"X0": X0, "U": U},
        spec=Specification(
            OUTPUT_SAFETY,
            {"safe_output": safe},
            description=f"{spec_id}: output in the safe box on [0, {HORIZON:g}] s",
            horizon=HORIZON,
        ),
        tags={"linear", "large", "verification", "stable", "python_only"},
        source=Source(
            REPORT,
            report_place,
            notes=f"model and sets: {PROPOSAL}, Tables 2.1-2.2; data: chahlaoui2002collection",
        ),
        setup={
            "tau": TAU,
            "outputs": p,
            "inputs": "time-varying",
            "X0_source": f"{PROPOSAL}, Table 2.2",
        },
        reported={"expected": expected, "instance": spec_id},
        status="verified",
        notes=_NOTES + tuple(notes),
    )


def benchmark_building_bds01() -> Benchmark:
    """Building model, BLDF01-BDS01: :math:`y_1(t) \\le 5.1 \\cdot 10^{-3}` on [0, 20]
    (expected to hold)."""
    return _entry(
        "building_bds01",
        "ARCH-BLD",
        "Building model, time-varying input, BDS01 (safe)",
        "building",
        _building_sets(),
        Box([-np.inf], [5.1e-3]),
        "safe",
        "BDS01",
        "Building benchmark, BLDF01, BDS01 (unnumbered specification)",
    )


def benchmark_building_bdu01() -> Benchmark:
    """Building model, BLDF01-BDU01: :math:`y_1(t) \\le 4 \\cdot 10^{-3}` on [0, 20]
    (expected to be violated)."""
    return _entry(
        "building_bdu01",
        "ARCH-BLD",
        "Building model, time-varying input, BDU01 (unsafe)",
        "building",
        _building_sets(),
        Box([-np.inf], [4e-3]),
        "unsafe",
        "BDU01",
        "Building benchmark, BLDF01, BDU01 (unnumbered specification)",
    )


def _iss_safe(bound):
    return Box([-np.inf, -np.inf, -bound], [np.inf, np.inf, bound])


def benchmark_iss_iss01() -> Benchmark:
    """ISS component 1r, ISSF01-ISS01: :math:`y_3(t) \\in [-7, 7] \\cdot 10^{-4}` on [0, 20]
    (expected to hold)."""
    return _entry(
        "iss_iss01",
        "ARCH-ISS",
        "International Space Station, time-varying inputs, ISS01 (safe)",
        "iss",
        _iss_sets(),
        _iss_safe(7e-4),
        "safe",
        "ISS01",
        "International Space Station benchmark, ISSF01, ISS01 (unnumbered specification)",
    )


def benchmark_iss_isu01() -> Benchmark:
    """ISS component 1r, ISSF01-ISU01: :math:`y_3(t) \\in [-5, 5] \\cdot 10^{-4}` on [0, 20]
    (expected to be violated)."""
    return _entry(
        "iss_isu01",
        "ARCH-ISS",
        "International Space Station, time-varying inputs, ISU01 (unsafe)",
        "iss",
        _iss_sets(),
        _iss_safe(5e-4),
        "unsafe",
        "ISU01",
        "International Space Station benchmark, ISSF01, ISU01 (unnumbered specification)",
        notes=(
            "[tran2017order] (Sec. 6) calls the full-order ISS safe for |y3| <= 5e-4 with the "
            "same time-varying input box; the report expects this instance to be violated, "
            "and ddma finds violations from 13.7 s on, worst 5.98e-4 at 19.2 s "
            "(literature-errata).",
        ),
    )


ENTRIES = {
    "building_bds01": benchmark_building_bds01,
    "building_bdu01": benchmark_building_bdu01,
    "iss_iss01": benchmark_iss_iss01,
    "iss_isu01": benchmark_iss_isu01,
}
