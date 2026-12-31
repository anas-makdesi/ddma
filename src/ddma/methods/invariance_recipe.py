"""Catalogue recipes of the invariant-set envelopes of :mod:`ddma.methods.invariance`
(monotone envelope and embedding envelope)."""

from __future__ import annotations

import numpy as np

from ..catalogue import Citation, Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import EMBED, SYNTH, _derived, _needs, _summary, lower_closed_order
from ..catalogue._knowledge import knowledge
from ..comparison._core import register
from ..comparison._tasks import safe_box
from ..core import (
    ANY_TRUE_TRANSITIONS,
    NoRecord,
)
from ..core.guarantee.builders import Scope

COMPLEXITY = {
    "ddma.monotone_envelope": Complexity(
        (
            ComplexityStep(
                "preprocessing (autonomous case)",
                "O(K)",
                Citation(SYNTH, "Sec. 4.4 (1)"),
            ),
            ComplexityStep(
                "search (autonomous case)",
                "O(C_max^n_x) nodes, unpruned",
                Citation(SYNTH, "Sec. 4.4 (2)"),
                "work per node not counted; pruning reduces the nodes in practice",
            ),
            ComplexityStep(
                "skyline (autonomous case)",
                "O(M log M + M^2)",
                Citation(SYNTH, "Sec. 4.4 (3)"),
            ),
            _derived(
                "ddma's search, controlled case",
                "O(C_max^(2 n_x) (n_x + m))",
                "the source states no cost for the controlled case (Sec. 5); ddma searches "
                "layer by layer and keeps only the maximal partial corners of each layer",
            ),
        )
    ),
    "ddma.embedding_envelope": Complexity(
        (
            _derived(
                "build",
                "O(K^2 n_x n log n)",
                "the source examines all unordered pairs of data points (Sec. 5); each pair's "
                "box check is a closed-form max-min with a sort over n coordinates",
            ),
            _derived("query", "O(B n_x) per point"),
        )
    ),
}


@register(
    "ddma.monotone_envelope",
    scope=Scope(time=("discrete",)),
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.monotone_envelope"],
    task="invariant_set",
    applies=_needs("safety", "signs", "lower_closed", "w"),
    sources=[Citation(SYNTH, "Thm. 1")],
    description="gridless safe envelope of a monotone system (union of lower sets)",
)
def _mono_env(b, ctx):
    from .invariance import monotone_envelope

    k = knowledge(b)
    n = b.n_x
    s = lower_closed_order(b, require_X=False)
    X, U, Xn = ctx.data(min(ctx.budget.n_data, ctx.budget.options.get("envelope_points", 5000)))
    safe, Us = b.spec.sets["safe"], b.sets["U"]
    env = monotone_envelope(
        X, Xn, U, k.w_lo, k.w_hi, x_lo=safe.lo, x_hi=safe.hi,
        state_signs=s[:n], input_signs=s[n:], u_lo=Us.lo, u_hi=Us.hi,
    )  # fmt: skip
    notes = ()
    if np.any(s != 1):
        notes = (
            "coordinate flips applied (the source treats a monotone increasing system): "
            "new, unproven (R-0022)",
        )
    g = _summary(env.guarantee)
    return Outcome(
        g, env, {"n_samples": len(X), "representation_size": env.n_corners}, "corners", notes,
        record=NoRecord(
            "no_abstract_system",
            "the envelope is a controlled invariant set computed from the data, with no "
            "abstract system",
        ),
    )  # fmt: skip


def _envelope_applies(b):
    why = _needs("safety", "jacobian", "bounded", "w")(b)
    if why:
        return why
    if not hasattr(b.sets.get("U"), "lo"):
        # boxes between data points of different inputs get an input interval, and the
        # envelope's controller may answer with a point between them (not an input)
        return "needs a box input set (the envelope interpolates between data inputs)"
    return None


@register(
    "ddma.embedding_envelope",
    scope=Scope(time=("discrete",)),
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY["ddma.embedding_envelope"],
    task="invariant_set",
    applies=_envelope_applies,
    sources=[Citation(EMBED, "Props. 1-3, Prop. 6, Sec. 6.2")],
    description="gridless safe envelope from monotone embeddings (union of invariant boxes)",
)
def _emb_env(b, ctx):
    from .invariance import embedding_envelope

    k = knowledge(b)
    n = b.n_x
    X, U, Xn = ctx.data(min(ctx.budget.n_data, ctx.budget.options.get("envelope_points", 2000)))
    S = safe_box(b)
    env = embedding_envelope(
        X, Xn, U, k.J_lo[:, :n], k.J_hi[:, :n], k.J_lo[:, n:], k.J_hi[:, n:],
        k.w_lo, k.w_hi, x_lo=S.lo, x_hi=S.hi,
    )  # fmt: skip
    disturbed = bool(np.any(k.w_lo != 0) or np.any(k.w_hi != 0))
    g = _summary(env.guarantee)  # no relation: no abstraction is built (M1 review, H4)
    notes = ()
    if disturbed:
        notes = (
            "robust version with disturbances: a ddma extension of the source, which has none "
            "(new, unproven, R-0018)",
        )
    n = {"n_samples": len(X), "representation_size": env.n_boxes}
    rec = NoRecord(
        "no_abstract_system",
        "the envelope is a union of invariant boxes computed from the data, with no abstract "
        "system",
    )
    return Outcome(g, env, n, "boxes", notes, record=rec)
