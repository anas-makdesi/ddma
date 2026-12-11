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

from dataclasses import replace

import numpy as np

from ..benchmarks.arch_linear import ENTRIES as _ARCH
from ..benchmarks.arch_linear import OUTPUT_SAFETY, sample_exact
from ..core import (
    Abstraction,
    Box,
    Citation,
    ErrorBound,
    Guarantee,
    LinearSystem,
    NoRecord,
    ReachSetInclusion,
    is_discrete_time,
)
from ..core import Method as CoreMethod
from ..methods.reachability import OutputRange, linear_output_range
from ._builtin import _summary
from ._core import (
    Complexity,
    ComplexityStep,
    Metric,
    Outcome,
    Task,
    register,
    register_metric,
    register_sampler,
    register_task,
)

TRAN = "tran2017order"
LGG = "leguernic2010reachability"
#: relative tolerance of the soundness checks (rounding in the range sums)
RTOL = 1e-9

for _eid in _ARCH:
    register_sampler(_eid, sample_exact)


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


# ----------------------------------------------------------------------------- methods

_RANGE_STEP = ComplexityStep(
    "range",
    "O(N m n_x^2)",
    None,
    "derived: N products of the m x n_x matrix C A^t with A (N horizon steps, m outputs)",
)


@register(
    "ddma.reachability.exact_linear_range",
    task="output_verification",
    sources=(Citation(LGG, "Props. 1-2 (form of eq. (9))"),),
    description="exact output range of the full-order linear system (support functions of "
    "the discrete-time reachable sets): the reference of the model-reduction track",
    access="model",
    complexity=Complexity((_RANGE_STEP,)),
)
def _exact(view, ctx):
    s = view.system
    N = horizon_steps(view)
    lo, hi = linear_output_range(s.A, s.B, s.C, view.sets["X0"], view.sets["U"], N, D=s.D)
    g = Guarantee(
        ReachSetInclusion(horizon=N),
        sources=(Citation(LGG, "Props. 1-2 (form of eq. (9))"),),
        note="exact output range: support function of the discrete-time reachable set in "
        "the direction of each output row (Le Guernic and Girard 2010, Props. 1-2; the sum "
        "has the form of their eq. (9)) [elementary step]; attained at every step and output",
    )
    res = OutputRange(lo, hi, lo, hi, guarantee=g)
    return Outcome(
        _summary(g),
        result=res,
        metrics={"representation_size": s.A.shape[0]},
        representation="states of the model the range is computed on",
        record=NoRecord(
            "no_abstract_system",
            "the exact output range of the full system itself: the reference of the track, "
            "with no second system",
        ),
    )


def _bt_applies(order):
    def applies(view):
        try:
            import scipy  # noqa: F401
        except ImportError:
            return "needs SciPy"
        n = view.n_x
        if order >= n:
            return f"order {order} is not below the state dimension {n}"
        return None

    return applies


_BT_COMPLEXITY = {
    "peak": ComplexityStep(
        "error bound",
        "O(K m (n_x + r)^2)",
        None,
        "derived: K exact steps of the error system (n_x + r states) until the Lyapunov tail "
        "is below the tolerance or K reaches max_steps",
    ),
    "horizon": ComplexityStep(
        "error range",
        "O(N m (n_x + r)^2)",
        None,
        "derived: N steps of the error system (n_x + r states); more than the exact range of "
        "the full model itself",
    ),
}


def _register_bt(order: int, bound_kind: str):
    """Register balanced truncation to ``order`` with the error bound ``bound_kind``:
    ``"peak"`` (ddma's exact-sum peak bound, all times, R-0030) or ``"horizon"`` (the exact
    per-step error range up to the horizon, :func:`ddma.methods.reduction.error_range`)."""
    suffix = "" if bound_kind == "peak" else ".horizon"
    if bound_kind == "peak":
        what = "widened by ddma's exact-sum peak error bound (all times; R-0030)"
    else:
        what = "plus the exact per-step range of the output error up to the horizon"

    @register(
        f"ddma.reduction.balanced_truncation.k{order}{suffix}",
        task="output_verification",
        applies=_bt_applies(order),
        sources=(Citation(TRAN, "Sec. 3.1; Lemma 2"),),
        parameters={
            "order": order,
            "bound": "exact_sum peak (ddma)" if bound_kind == "peak" else "error_range (ddma)",
            **({"max_steps": "options['bt_max_steps'], default 20000"} if bound_kind == "peak"
               else {}),
        },
        description=f"balanced truncation to order {order}, exact range of the reduced model, "
        + what,
        access="model",
        complexity=Complexity(
            (
                ComplexityStep(
                    "reduction",
                    "O(n_x^3)",
                    None,
                    "derived: two Lyapunov equations, a Cholesky factorisation and an SVD",
                ),
                _BT_COMPLEXITY[bound_kind],
                replace(_RANGE_STEP, cost="O(N m r^2)", note="derived: on the reduced model"),
            )
        ),
    )  # fmt: skip
    def run(view, ctx):
        from ..methods.reduction import BoxImage, balanced_truncation, error_range, peak_error_bound

        s = view.system
        X0, U = view.sets["X0"], view.sets["U"]
        N = horizon_steps(view)
        concrete = replace(s, initial=X0) if s.initial is not X0 else s
        bt = balanced_truncation(concrete, order)
        r = bt.reduced
        rlo, rhi = linear_output_range(r.A, r.B, r.C, X0, U, N, D=r.D, T=bt.W.T)
        if bound_kind == "peak":
            max_steps = int(ctx.budget.options.get("bt_max_steps", 20_000))
            bound = peak_error_bound(bt, X0, U, method="exact_sum", max_steps=max_steps)
            eps = np.asarray(bound.epsilon, float)
            elo, ehi = -eps, eps
            record = bt.as_abstraction(bound=bound)
            deps = tuple(record.guarantees)
            info = {"epsilon": eps, "steps": bound.steps}
            note = (
                "epsilon = " + ", ".join(f"{v:.3g}" for v in eps) + f" ({bound.steps} exact steps)"
            )
            extra = {"error_bound_steps": bound.steps}
        else:
            elo, ehi = error_range(bt, X0, U, steps=N)
            deps = (
                Guarantee(
                    ErrorBound(
                        metric="y_i(t) - y_r,i(t) in [lo_i(t), hi_i(t)] for t <= horizon",
                        value=float(np.max(np.maximum(-elo, ehi))),
                    ),
                    sources=(Citation(LGG, "Props. 1-2 (form of eq. (9))"),),
                    note="exact range of the error system's output (support functions of the "
                    "discrete-time reachable sets)",
                ),
            )
            peak = np.max(np.maximum(-elo, ehi), axis=0)
            info = {"epsilon": peak}
            note = "largest error on the horizon = " + ", ".join(f"{v:.3g}" for v in peak)
            extra = {}
            # no relation over all times: the record holds the per-step error range only,
            # for the pairs (x0, W^T x0), x0 in X0, under the same input in U (as the
            # peak branch's record, ddma.methods.reduction.BalancedTruncation.as_abstraction)
            record = Abstraction(
                replace(concrete, input_space=U),
                replace(r, input_space=U, initial=BoxImage(bt.W.T.copy(), X0)),
                None, deps,
                CoreMethod(f"ddma.reduction.balanced_truncation.k{order}.horizon",
                           tuple(deps[0].sources), {"order": order, "horizon": N}),
            )  # fmt: skip
        grow = (
            (Citation(TRAN, "Lemma 2 (dual form: output set grown by the error bound)"),)
            if bound_kind == "peak"
            else ()
        )
        g = Guarantee(
            ReachSetInclusion(horizon=N),
            sources=grow,
            depends_on=deps,
            note="exact range of the reduced model over W^T X0 and U, plus the error bound; "
            "attained values: the reduced extremes plus the error bound on the other side "
            "[elementary: one input and initial state drive both systems]"
            + (
                ""
                if bound_kind == "peak"
                else "; the per-step error range is not in Tran et al. 2017 [elementary]"
            ),
        )
        res = OutputRange(
            rlo + elo,
            rhi + ehi,
            rlo + ehi,
            rhi + elo,
            guarantee=g,
            info={**info, "order": order},
        )
        return Outcome(
            _summary(g),
            result=res,
            metrics={"representation_size": order, **extra},
            representation="states of the reduced model",
            notes=(note,),
            record=record,
        )

    return run


for _k in (10, 20, 30, 40):
    for _kind in ("peak", "horizon"):
        _register_bt(_k, _kind)
