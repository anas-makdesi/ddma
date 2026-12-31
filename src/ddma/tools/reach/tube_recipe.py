"""CORA and JuliaReach as grid-free verifiers on the output-verification track.

Methods (model track, task ``output_verification``):

- ``ddma.reach_tools.cora.tube``: CORA's reach tube of the entry's continuous-time linear
  system over the whole horizon (``linearSys`` reach, automated tuning,
  [wetzlinger2023fully], Alg. 2), :func:`ddma.tools.reach.tubes.cora_linear_tube`;
- ``ddma.reach_tools.juliareach.tube``: JuliaReach's tube (``LGG09`` support functions in the
  output directions, [leguernic2010reachability]),
  :func:`ddma.tools.reach.tubes.juliareach_linear_tube`.

The tools answer the source's question, which is harder than the harness's: every input
signal with values in ``U`` (time-varying) and every time, not only inputs held over a
sampling period and the sampling instants. The bounds at each instant are the hull of the
tube's sets whose time interval contains it, so they contain the sampled system's range
[elementary: a zero-order-hold input is one of the signals and every instant lies in some
interval] and the harness's soundness check against the exact sampled range applies
unchanged. ``looseness`` then also counts what the stronger question costs (the tube
between instants and the larger input class). The extra metric ``proved_safe_dense_time``
is 1 when the whole tube lies in the safe set, a proof of the source's continuous-time
instance; ``dense_time_margin`` is the smallest distance from the
tube's overall bounds to a finite bound of the safe set (negative when the tube leaves it).
The tubes give outer bounds only (no attained values), so a violated instance stays
undecided; falsification (CORA's ``verify``, inner approximations)
is not wired in yet.

Settings: CORA's error bound (output space; CORA divides it by :math:`\\|C\\|_2` itself,
after [wetzlinger2023fully], Prop. 5) is 1 % of the smallest finite bound of the safe
output set in absolute value, or of the half-width of an output's safe interval when that is
smaller. JuliaReach's step is the one of its documented ARCH example for the model (building
:math:`\\delta = 0.004`, space station :math:`6 \\cdot 10^{-4}` with a sparse matrix
exponential; ReachabilityAnalysis.jl examples "Building" and "International Space Station"),
else a tenth of the sampling period. Budget options ``cora_error``, ``cora_options``,
``juliareach_delta``, ``juliareach_options`` override them.

The tools are optional: without MATLAB + CORA or Julia + ReachabilityAnalysis.jl the runs
are reported as not applicable. They run in GitHub Actions (``outside-tools.yml``).
"""

from __future__ import annotations

import numpy as np

from ...catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ...catalogue._helpers import _summary
from ...comparison._core import register
from ...comparison._verification import horizon_steps
from ...core import Citation, Guarantee, LinearSystem, NoRecord, ReachSetInclusion
from ...core.guarantee.builders import Scope
from ...core.system.timedomain import TimeScope, is_continuous_time
from ...methods.reachability import OutputRange

#: fraction of the smallest finite safe bound used as CORA's output error
CORA_ERROR_FRACTION = 0.01
#: CORA error bound (output space) per catalogue entry where the default rule is too costly:
#: on the 270-state space station, 7e-6 (1 % of the safe bound) and 5e-5 both exhausted the
#: GitHub runner (stopped after 8 and 11 minutes); 1.6e-3 finished in 43 s. 2e-3 is used, so
#: CORA's tube there cannot prove ISS01 (margin about 1e-5); CORA's own verification
#: algorithm (``verify``) is the tool's route for that instance (not wired in yet)
CORA_SETTINGS = {"ARCH-ISS": {"error": 2e-3}}
#: JuliaReach step and options per catalogue entry (the tool's documented ARCH examples)
JULIAREACH_SETTINGS = {
    "ARCH-BLD": {"delta": 0.004, "options": {}},
    "ARCH-ISS": {"delta": 6e-4, "options": {"sparse": True, "cache": False}},
}


def _entry(view):
    from ...benchmarks import get

    try:
        return get(view.id)
    except Exception:
        return None


def _applies(view):
    e = _entry(view)
    if e is None:
        return "needs a registered benchmark entry (the tools get its continuous-time system)"
    s = e.system
    if not (isinstance(s, LinearSystem) and is_continuous_time(s.time)):
        return "needs a continuous-time linear system (the tools' linear algorithms)"
    if getattr(s, "disturbance", None) is not None:
        return "disturbances are not passed to the tools yet"
    if getattr(view.time, "period", None) is None:
        return "needs the sampling period the harness checks at"
    return None


def _available(tool):
    from . import cora_available, juliareach_available
    from .tubes import session_override

    if session_override(tool) is not None:
        return True
    return cora_available() if tool == "cora" else juliareach_available()


def cora_error(view) -> float:
    """CORA's error bound for an entry, in the output space (see the module): 1 % of the
    smallest of the finite safe bounds in absolute value and the half-widths of the bounded
    safe intervals (1 % of 1 when there is none)."""
    safe = view.spec.sets["safe_output"]
    lo, hi = np.asarray(safe.lo, float), np.asarray(safe.hi, float)
    b = np.abs(np.concatenate([lo, hi]))
    half = (hi - lo) / 2
    cand = np.concatenate([b, half])
    cand = cand[np.isfinite(cand) & (cand > 0)]
    scale = float(cand.min()) if cand.size else 1.0
    return CORA_ERROR_FRACTION * scale


def tube_problem(view, ctx, tool):
    """``(A, B, C, D, X0, U, T, N, tau, settings)`` of the tube a method asks the tool for:
    the entry's continuous-time matrices, the view's ``X0`` and ``U``, the horizon
    :math:`T = N \\tau` of the checked instants and the tool settings. Shared with the
    GitHub Actions roundtrip so that it sends the same requests."""
    e = _entry(view)
    s = e.system
    A, B, C = (np.asarray(M, float) for M in (s.A, s.B, s.C))
    D = None if s.D is None else np.asarray(s.D, float)
    tau = float(view.time.period)
    N = horizon_steps(view)
    # the whole horizon (the dense-time verdict needs it), at least up to the last instant
    T = max(N * tau, float(view.spec.horizon))
    opts = ctx.budget.options if ctx is not None else {}
    if tool == "cora":
        default = CORA_SETTINGS.get(e.catalogue_id, {}).get("error", cora_error(view))
        settings = {
            "error": float(opts.get("cora_error", default)),
            "options": dict(opts.get("cora_options", {})),
        }
    else:
        default = JULIAREACH_SETTINGS.get(e.catalogue_id, {"delta": tau / 10, "options": {}})
        settings = {
            "delta": float(opts.get("juliareach_delta", default["delta"])),
            "options": {**default["options"], **dict(opts.get("juliareach_options", {}))},
        }
    return A, B, C, D, view.sets["X0"], view.sets["U"], T, N, tau, settings


def compute_tube(view, ctx, tool, session=None):
    """The tool's :class:`~ddma.tools.reach.tubes.OutputTube` for the entry, and ``N``,
    ``tau``."""
    from .tubes import cora_linear_tube, juliareach_linear_tube

    A, B, C, D, X0, U, T, N, tau, st = tube_problem(view, ctx, tool)
    if tool == "cora":
        tube = cora_linear_tube(
            A, B, C, X0, U, T, error=st["error"], D=D, options=st["options"], session=session
        )
    else:
        tube = juliareach_linear_tube(
            A, B, C, X0, U, T, delta=st["delta"], D=D, options=st["options"], session=session
        )
    return tube, N, tau


def _run(view, ctx, tool):
    from .tubes import CORA_TUBE_SOURCES, JULIAREACH_TUBE_SOURCES, TubeError, tube_assumption

    if not _available(tool):
        raise NotApplicable(
            "needs MATLAB with CORA (MATLAB Engine for Python or matlab -batch)"
            if tool == "cora"
            else "needs Julia with ReachabilityAnalysis.jl (ddma.tools.reach.setup_juliareach)"
        )
    try:
        tube, N, tau = compute_tube(view, ctx, tool)
    except TubeError as err:
        raise NotApplicable(f"the tool gave no tube: {err}") from err
    times = tau * np.arange(N + 1)
    lo, hi = tube.at_instants(times)
    safe = view.spec.sets["safe_output"]
    olo, ohi = tube.overall()
    dense_safe = bool(np.all(olo >= safe.lo) and np.all(ohi <= safe.hi))
    gaps = np.concatenate([olo - safe.lo, safe.hi - ohi])
    gaps = gaps[np.isfinite(gaps)]
    margin = float(gaps.min()) if gaps.size else float("inf")
    name = tube.tool
    sources = CORA_TUBE_SOURCES if tool == "cora" else JULIAREACH_TUBE_SOURCES
    g = Guarantee(
        ReachSetInclusion(horizon=N),
        # the tube covers every time of [0, t1] and every input signal in U (no hold)
        time_scope=TimeScope("all_times", note="the tool's tube over the horizon"),
        assumptions=(tube_assumption(name, tube.info.get("options", {})),),
        sources=sources,
        note=f"{name}'s tube over [0, {tube.t1.max():g}] for every input signal in U; bounds at "
        "each sampling instant = hull of the tube's sets whose time interval contains it, "
        "so they contain the sampled system's range [elementary: a zero-order-hold input "
        "is one of the signals]; no attained values (outer bounds only)",
    )
    res = OutputRange(
        lo, hi, guarantee=g, info={"tube": tube, "proved_safe_dense_time": dense_safe}
    )
    opts = tube.info.get("options", {})
    setting = (
        f"error {opts.get('error', float('nan')):.3g} (output space), linAlg "
        f"{opts.get('linAlg', '?')}"
        if tool == "cora"
        else f"delta {opts.get('delta', float('nan')):g}, sparse {opts.get('sparse')}"
    )
    return Outcome(
        _summary(g),
        result=res,
        metrics={
            "representation_size": tube.n_sets,
            "proved_safe_dense_time": float(dense_safe),
            "dense_time_margin": margin,
            "tool_time_s": tube.info.get("time_s", float("nan")),
        },
        representation="sets in the tool's tube",
        record=NoRecord(
            "no_abstract_system",
            "an outer tube of the full system's reachable outputs, with no second system",
        ),
        notes=(
            f"{name} {tube.info.get('version', '?')}: {tube.n_sets} sets; {setting}; tool "
            f"time {tube.info.get('time_s', float('nan')):.3g} s",
            "the tube covers every time and every input signal in U (the source's "
            "question); whole tube in the safe set: " + ("yes" if dense_safe else "no"),
            "sound by the method's published result; the tool's output is used as returned "
            "(implementation and rounding trusted)",
        ),
    )


def _complexity(what):
    return Complexity(
        (
            ComplexityStep(
                "tube",
                what,
                None,
                "the tool's own cost; one run over the whole horizon, no grid",
            ),
            ComplexityStep(
                "instants",
                "O((K + N) p)",
                None,
                "derived: one pass over the K sets per instant range (N instants, p outputs)",
            ),
        )
    )


@register(
    "ddma.reach_tools.cora.tube",
    scope=Scope(time=("sampled",), disturbance="none"),
    task="output_verification",
    applies=_applies,
    sources=[
        Citation("althoff2015introduction", "the CORA toolbox (toolbox paper)"),
        Citation("wetzlinger2023fully", "Alg. 2, Sec. IV-B (automated tuning); Prop. 5"),
    ],
    parameters={
        "tool": "CORA linearSys reach, linAlg adaptive",
        "error": f"{CORA_ERROR_FRACTION:g} x smallest finite safe output bound or half-width, "
        "output space (option cora_error)",
    },
    description="CORA (Althoff) as a grid-free verifier: one reach tube of the "
    "continuous-time linear system over the horizon (automated tuning, time-varying inputs), "
    "bounds at the sampling instants from the tube",
    access="model",
    complexity=_complexity(
        "O(K n_x^2 (n_x + order n_x)) for K adaptive steps of zonotopes of the given order"
    ),
    version="1",
)
def _cora_tube(view, ctx):
    return _run(view, ctx, "cora")


@register(
    "ddma.reach_tools.juliareach.tube",
    scope=Scope(time=("sampled",), disturbance="none"),
    task="output_verification",
    applies=_applies,
    sources=[
        Citation("bogomolov2019juliareach", "the JuliaReach toolbox (toolbox paper)"),
        Citation("leguernic2010reachability", "support-function algorithm (LGG09)"),
    ],
    parameters={
        "tool": "JuliaReach LGG09, template directions +-C_i, default discretisation Forward",
        "delta": "documented ARCH step per model (building 0.004, space station 6e-4), else "
        "tau / 10 (option juliareach_delta)",
    },
    description="JuliaReach (LGG09 support functions) as a grid-free verifier: one reach "
    "tube of the continuous-time linear system over the horizon in the output directions "
    "(time-varying inputs), bounds at the sampling instants from the tube",
    access="model",
    complexity=_complexity("O((T / delta) 2 p n_x^2) support-function evaluations"),
    version="1",
)
def _juliareach_tube(view, ctx):
    return _run(view, ctx, "juliareach")
