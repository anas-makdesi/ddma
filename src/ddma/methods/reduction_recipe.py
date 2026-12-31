"""Catalogue recipes of balanced truncation with error bounds (:mod:`ddma.methods.reduction`)
on the ``output_verification`` task."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary
from ..comparison._core import (
    register,
)
from ..comparison._verification import LGG, TRAN, horizon_steps
from ..core import (
    Abstraction,
    Citation,
    ErrorBound,
    Guarantee,
    ReachSetInclusion,
)
from ..core import Method as CoreMethod
from ..core.guarantee.builders import Scope
from .reachability import OutputRange, linear_output_range
from .reachability_recipe import _RANGE_STEP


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
        scope=Scope(time=("discrete",), disturbance="none"),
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
        from .reduction import BoxImage, balanced_truncation, error_range, peak_error_bound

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
