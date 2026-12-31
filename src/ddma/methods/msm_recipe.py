"""Catalogue recipe of the minimal simulating map (:mod:`ddma.methods.msm`)."""

from __future__ import annotations

import numpy as np

from ..catalogue import Citation, Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import TAC, _derived, _needs, _summary
from ..catalogue._knowledge import knowledge
from ..catalogue._records import map_record
from ..comparison._core import register
from ..core import (
    ANY_TRUE_TRANSITIONS,
)
from ..core.guarantee.builders import Scope

COMPLEXITY = {
    "ddma.minimal_simulating_map": Complexity(
        (
            _derived("build", "O(K n)", "keeps the (sign-flipped) samples"),
            ComplexityStep(
                "query",
                "O(K) per point",
                Citation(TAC, "Sec. II-C.2 (straightforward algorithm: O(|K| x |Q|))"),
                "one pass over the data per evaluation point, read from the source's bound "
                "for all |Q| cells; ddma: O(K n m) per point",
            ),
        )
    ),
}


# ----------------------------------------------------------------------------- model task


@register(
    "ddma.minimal_simulating_map",
    scope=Scope(time=("static",)),
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.minimal_simulating_map"],
    task="model",
    applies=_needs("map", "signs", "w"),
    sources=[Citation(TAC, "Thm. 1")],
    description="minimal (a.e.) simulating map of the samples used (pointwise, no partition); "
    "uses at most options['msm_points'] (default 20,000) samples, as each query costs "
    "O(samples)",
)
def _msm(b, ctx):
    from .. import MinimalSimulatingMap

    k = knowledge(b)
    X, U, Y = ctx.data(min(ctx.budget.n_data, ctx.budget.options.get("msm_points", 20_000)))
    Z = np.hstack([X, U])
    m = MinimalSimulatingMap(Z, Y, k.w_lo, k.w_hi, signs=k.signs)
    g = _summary(m.guarantee)
    note = ("evaluated lazily: its cost is in query_time_s, not runtime_s",)
    n = {"n_samples": len(Z), "representation_size": len(Z)}
    rec = map_record(
        b, m, m.guarantee, name="ddma.MinimalSimulatingMap", n_r=Y.shape[1],
        parameters={"n_samples": len(Z)}, w_lo=k.w_lo, w_hi=k.w_hi,
    )  # fmt: skip
    return Outcome(g, m, n, "data points", note, record=rec)
