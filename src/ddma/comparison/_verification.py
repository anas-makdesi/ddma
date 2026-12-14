"""Output verification task and the model-reduction methods of the comparison harness.

Task ``output_verification`` (specification kind ``"output_safety"``): decide whether the
output of the system stays in the safe box ``spec.sets["safe_output"]`` at every step of the
horizon, for every initial state in ``X0`` and every input sequence with values in ``U`` (the
inputs are not chosen). A method returns an :class:`ddma.methods.reachability.OutputRange`: outer
bounds on the outputs per step and, optionally, values known to be attained. The task
decides from them:

- *proved safe*: the outer bounds lie in the safe box at every step;
- *proved unsafe*: some attained value leaves the safe box;
- *undecided* otherwise.

For a linear entry the harness computes the exact range itself
(:func:`ddma.methods.reachability.linear_output_range`, never shown to methods) and scores every
result against it: a wrong verdict or bounds that miss the exact range refute the run, and
``looseness`` (summed widths over the exact ones, >= 1 for sound bounds) measures how tight
it is. Built-in methods:

- ``ddma.reachability.exact_linear_range`` (model track): the exact range at full order,
  the reference;
- ``ddma.reduction.balanced_truncation.k<r>`` (model track, r = 10, 20, 30, 40): reduce by
  balanced truncation [tran2017order] (square-root form), compute the reduced model's exact
  range over the image of ``X0``, and widen it by ddma's exact-sum peak error bound
  (R-0030; for a box specification this is the dual of [tran2017order], Lemma 2, which
  shrinks the safe set by the bound). The attained values are the reduced extremes moved
  towards the inside by the bound [elementary: the same input and initial state drive both
  systems];
- ``ddma.reduction.balanced_truncation.k<r>.horizon``: the same with the exact per-step range
  of the error up to the horizon (:func:`ddma.methods.reduction.error_range`) in place of the peak
  bound [elementary; not in the source].

This gives the "bound versus order" comparison of the model-reduction track (design doc of
2026-12-08). Entries: :mod:`ddma.benchmarks.arch_linear`.
"""

from __future__ import annotations

import numpy as np

from ..benchmarks.arch_linear import ENTRIES as _ARCH
from ..benchmarks.arch_linear import OUTPUT_SAFETY, sample_exact
from ..core import (
    Box,
    LinearSystem,
    is_discrete_time,
)
from ..methods.reachability import linear_output_range
from ._core import (
    Metric,
    Outcome,
    Task,
    register_metric,
    register_sampler,
    register_task,
)

TRAN = "tran2017order"


LGG = "leguernic2010reachability"


#: relative tolerance of the soundness checks (rounding in the range sums)
RTOL = 1e-9


for _eid in _ARCH:
    register_sampler(_eid, sample_exact, scheme="exact")


def horizon_steps(entry) -> int:
    """The horizon of an ``output_safety`` entry (or a method's view of it) in steps: the
    specification's ``horizon`` divided by the sampling period, rounded down (with a 1e-9
    tolerance) so that no checked instant lies after the horizon, or taken as steps when
    the system has no period."""
    h = float(entry.spec.horizon)
    period = getattr(entry.time if hasattr(entry, "time") else entry.system.time, "period", None)
    return int(np.floor(h / period + 1e-9)) if period else int(np.floor(h + 1e-9))


# ----------------------------------------------------------------------------- the task

for _m in (
    Metric(
        "decided",
        "1 when the result proves the instance safe or proves it unsafe, 0 when it decides nothing",
        "",
        "higher",
        family="outcome",
        kind="semantic",
    ),
    Metric(
        "proved_safe",
        "1 when the outer bounds lie in the safe output set at every step of the horizon",
        "",
        family="outcome",
        kind="semantic",
        use_in_dominance=False,
    ),
    Metric(
        "proved_unsafe",
        "1 when some value the result says is attained leaves the safe output set",
        "",
        family="outcome",
        kind="semantic",
        use_in_dominance=False,
    ),
    Metric(
        "looseness",
        "summed widths of the outer bounds over the summed widths of the exact output range "
        "(all steps and outputs; >= 1 for sound bounds, 1 is exact)",
        "",
        "lower",
        family="tightness",
        kind="semantic",
    ),
    Metric(
        "bound_violation",
        "largest amount by which the exact range leaves the outer bounds, or an attained "
        "value lies beyond the exact range, relative to the largest absolute exact value of "
        "that output (0 for a sound result)",
        "",
        "lower",
        family="soundness",
        kind="semantic",
    ),
    Metric(
        "wrong_verdict",
        "1 when the result proves safe an instance whose exact range leaves the safe set, "
        "or proves unsafe one whose exact range stays in it (at the sampling instants)",
        "",
        "lower",
        family="soundness",
        kind="semantic",
    ),
):
    register_metric(_m)


def _verification_applies(b):
    if b.spec.kind != OUTPUT_SAFETY:
        return f"needs an output-safety specification (entry has {b.spec.kind!r})"
    if not is_discrete_time(b.system):
        return (
            "needs a discrete-time system, or a continuous-time one with a sampling period "
            "(setup['tau']), which the harness then samples"
        )
    if not isinstance(b.system, LinearSystem):
        return (
            "the harness checks results against the exact output range, which it computes "
            "for linear systems only (simulation-based checks for other systems: open)"
        )
    c = getattr(b.system, "c", None)
    if c is not None and np.any(np.asarray(c, float)):
        return "needs a linear system without affine term (the exact range leaves it out)"
    for key in ("X0", "U"):
        S = b.sets.get(key)
        if not (isinstance(S, Box) and np.all(np.isfinite(S.lo)) and np.all(np.isfinite(S.hi))):
            return f"needs a bounded box {key}"
    safe = b.spec.sets.get("safe_output")
    if not isinstance(safe, Box):
        return "needs a box safe_output"
    if safe.dim != np.asarray(b.system.C).shape[0]:
        return "safe_output must have one interval per output"
    if b.spec.horizon is None:
        return "needs a specification with a horizon"
    return None


def exact_range(benchmark):
    """The exact output range ``(lo, hi)`` of a linear entry over its horizon (the
    harness's reference; not given to methods)."""
    s = benchmark.system
    return linear_output_range(
        s.A, s.B, s.C, benchmark.sets["X0"], benchmark.sets["U"], horizon_steps(benchmark), D=s.D
    )


def verdict(result, safe: Box):
    """``(proved_safe, proved_unsafe)`` of an :class:`~ddma.methods.reachability.OutputRange`
    against the safe box."""
    lo, hi = result.output_bounds()
    proved_safe = bool(np.all(lo >= safe.lo) and np.all(hi <= safe.hi))
    att = result.attained_bounds()
    proved_unsafe = False
    if att is not None:
        alo, ahi = att
        proved_unsafe = bool(np.any(alo < safe.lo) or np.any(ahi > safe.hi))
    return proved_safe, proved_unsafe


def evaluate_output_verification(benchmark, outcome: Outcome, ctx) -> dict:
    """Metrics of an output-range result on an ``output_safety`` entry: the verdict from
    the result alone, then the checks against the exact range (see the module)."""
    res = outcome.result
    safe = benchmark.spec.sets["safe_output"]
    N = horizon_steps(benchmark)
    lo, hi = (np.asarray(a, float) for a in res.output_bounds())
    if lo.shape[0] != N + 1:
        raise ValueError(f"the result covers {lo.shape[0] - 1} steps, the horizon is {N}")
    proved_safe, proved_unsafe = verdict(res, safe)
    elo, ehi = exact_range(benchmark)
    # relative to the largest exact value of each output; an output that is identically 0
    # is measured in absolute terms (floor 1), so rounding cannot blow up
    scale = np.max(np.abs(np.vstack([elo, ehi])), axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    miss = np.maximum(lo - elo, ehi - hi)
    att = res.attained_bounds()
    if att is not None:
        alo, ahi = (np.asarray(a, float) for a in att)
        miss = np.maximum(miss, np.maximum(elo - alo, ahi - ehi))
    violation = float(np.max(np.max(miss, axis=0) / scale))
    exact_safe = bool(np.all(elo >= safe.lo) and np.all(ehi <= safe.hi))
    wrong = (proved_safe and not exact_safe) or (proved_unsafe and exact_safe)
    width = float(np.sum(ehi - elo))
    return {
        "decided": float(proved_safe or proved_unsafe),
        "proved_safe": float(proved_safe),
        "proved_unsafe": float(proved_unsafe),
        "looseness": float(np.sum(hi - lo) / width) if width > 0 else float("nan"),
        "bound_violation": max(0.0, violation),
        "wrong_verdict": float(wrong),
    }


def _vacuous(m):
    return None if m.get("decided") else "decides neither safe nor unsafe"


def _refuted(m):
    bad = []
    if m.get("wrong_verdict"):
        bad.append("wrong verdict")
    if m.get("bound_violation", 0.0) > RTOL:
        bad.append(f"bound_violation = {m['bound_violation']:.3g}")
    return ", ".join(bad) or None


def _notes(b):
    exp = b.reported.get("expected")
    if exp is None:
        return ()
    return (
        f"source's expected verdict (continuous time, any input signal): {exp}; the harness "
        "checks the sampling instants with inputs held over a period",
    )


register_task(
    Task(
        "output_verification",
        "decide whether the output stays in the safe set over the horizon for every "
        "initial state and input signal, from outer output bounds and attained values",
        evaluate_output_verification,
        (
            "decided",
            "proved_safe",
            "proved_unsafe",
            "looseness",
            "bound_violation",
            "wrong_verdict",
        ),
        applies=_verification_applies,
        capabilities=(),
        vacuous=_vacuous,
        refuted=_refuted,
        notes=_notes,
    )
)
