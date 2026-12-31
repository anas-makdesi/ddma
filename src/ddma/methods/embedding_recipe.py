"""Embedding systems (Harapanahalli, Jafarpour and Coogan, ADHS 2024; Makdesi, Zamani and
Jafarpour, IFAC 2026) in the comparison harness, through the route to a finite abstraction.

- ``ddma.embedding.natural`` (model track, ``invariant_set`` task): the natural inclusion
  function of the entry's known step (interval arithmetic, [harapanahalli2024immrax] Prop. 4)
  plus the entry's additive disturbance bounds, one step of the discrete-time embedding per
  cell and input point, the grid abstraction and the maximal safety controller. Needs a step
  written with operations :mod:`ddma.numerics.interval` supports (checked by one evaluation).
- ``ddma.embedding.jacobian`` (model track, ``invariant_set`` task): the Jacobian-based
  inclusion function (Prop. 5) with the entry's constant Jacobian bounds, centred at the
  cell centre: one evaluation of the step per cell and input point (the bounded-derivative
  method ``ddma.jacobian_image.safety`` uses r^n points per cell with the same bounds).

Both use the grid and input points of ``ddma.mixed_monotone.sign_stable``, so the three
model-based box-image methods are compared on the same abstraction.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import CellSet, _needs, _summary, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope

IMMRAX = "harapanahalli2024immrax"
EMB = "makdesi2026embeddings"


def _raw_step(sysm):
    """The entry's step as a function of rows (x, u) without disturbance, written so that
    :mod:`ddma.numerics.interval` can evaluate it, or None."""
    n_w = int(getattr(sysm, "n_w", 0) or 0)
    dyn = getattr(sysm, "dynamics", None)
    if dyn is not None:

        def f(x, u):
            z = np.zeros((x.shape[0], n_w))
            return dyn(x, u, z)

        return f
    A = getattr(sysm, "A", None)
    if A is not None and getattr(sysm, "B", None) is not None:
        A, B = np.asarray(sysm.A, float), np.asarray(sysm.B, float)
        c = np.zeros(A.shape[0]) if getattr(sysm, "c", None) is None else np.asarray(sysm.c, float)

        def f(x, u):
            return x @ A.T + u @ B.T + c

        return f
    return None


def _natural_ok(b):
    from ..numerics.interval import Interval

    f = _raw_step(b.system)
    if f is None:
        return "the entry's step is not available as a function"
    X, U = b.sets["X"], b.sets["U"]
    if not hasattr(U, "lo"):
        return "needs a box input set (the natural inclusion evaluates the step on it)"
    try:
        out = f(Interval(X.lo[None], X.hi[None]), Interval(U.lo[None], U.hi[None]))
    except (TypeError, ValueError) as e:
        return f"the entry's step cannot be evaluated in interval arithmetic ({e})"
    if not isinstance(out, Interval) or out.shape != (1, b.n_x):
        return "the entry's step did not return an interval of the state's size"
    return None


def _cells(b):
    from ..catalogue._helpers import ctx_cells

    return ctx_cells(b)


def _common_applies(b):
    why = _needs("safety", "bounded")(b)
    if why:
        return why
    k = knowledge(b)
    if k.excluded:
        return f"excluded: {k.excluded}"
    if k.w_lo is None:
        return "needs additive disturbance bounds (in state units)"
    if float(_cells(b)) ** b.n_x > 5e6:
        return "state grid too large for a symbolic abstraction"
    return None


def _natural_applies(b):
    return _common_applies(b) or _natural_ok(b)


def _jacobian_applies(b):
    return _common_applies(b) or _needs("jacobian")(b)


def _complexity(evals: str):
    return Complexity(
        (
            ComplexityStep(
                "abstraction",
                f"O(|Q| |P| {evals}): one embedding step per (cell, input point), + "
                "O(|Q| |P| n_x) indexing",
                None,
                "derived: one inclusion-function evaluation per cell and input point; gridded "
                "successors as in ddma.methods.symbolic.build_box_abstraction",
            ),
            ComplexityStep(
                "synthesis",
                "O(|Q| |P| T) for T rounds of the fixed point (box sums over the successors)",
                None,
                "derived for ddma.safety; T is at most the number of cells",
            ),
        )
    )


def _inputs(view, ctx):
    k_u = int(ctx.budget.options.get("input_cells", int(ctx.budget.cells)))
    return input_points(view.sets["U"], k_u)


def _run(view, ctx, inclusion, what: str):
    from .embedding import EmbeddingSystem, build_embedding_abstraction, safety_controller

    k = knowledge(view)
    n = view.n_x
    X = view.sets["X"]
    emb = EmbeddingSystem(inclusion, W=(np.asarray(k.w_lo, float), np.asarray(k.w_hi, float)), X=X)
    cells = int(ctx.budget.cells)
    abst = build_embedding_abstraction(emb, X, _inputs(view, ctx), [cells] * n)
    S = view.spec.sets["safe"]
    ctrl = safety_controller(abst, S.lo, S.hi)
    res = CellSet(ctrl)
    metrics = {
        "n_samples": 0,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    notes = (
        f"{what}; additive disturbance from the entry's knowledge; {abst.n_inputs} input points",
    )
    return Outcome(
        _summary(res.guarantee), res, metrics, "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip


_SOURCES = [
    Citation(EMB, "Def. 3, Prop. 1 (embedding, inclusion property)"),
    Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
    Citation("tabuada2009verification", "Thm. 6.6"),
]
_PARAMS = {
    "cells": "budget cells per state axis, uniform grid on X",
    "inputs": "options['input_cells'] (default: budget cells) points per input axis, ends "
    "included (as ddma.mixed_monotone.sign_stable); a finite input set uses its own points",
}


@register(
    "ddma.embedding.natural",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_natural_applies,
    sources=[Citation(IMMRAX, "Prop. 4 (natural inclusion function)")] + _SOURCES,
    parameters=_PARAMS,
    description="discrete-time embedding of the KNOWN system with its natural inclusion "
    "function (interval arithmetic on the entry's step, ddma.methods.embedding), one step per cell "
    "and input point, grid abstraction, maximal safety controller",
    access="model",
    complexity=_complexity("c_I (one interval evaluation of the step, about 2-4 c_f)"),
    version="2",
)
def _embedding_natural(view, ctx):
    from .embedding import natural_inclusion

    n, m = view.n_x, view.n_u
    f = _raw_step(view.system)

    def F(x, u, w):
        return f(x, u) + w

    inc = natural_inclusion(F, n, m, n, origin="the entry's step in interval arithmetic")
    return _run(view, ctx, inc, "natural inclusion function of the entry's step")


@register(
    "ddma.embedding.jacobian",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_jacobian_applies,
    sources=[Citation(IMMRAX, "Prop. 5 (Jacobian-based inclusion function)")] + _SOURCES,
    parameters=_PARAMS,
    description="discrete-time embedding of the KNOWN system with the Jacobian-based "
    "inclusion function (Prop. 5) from the entry's constant Jacobian bounds, centred at the "
    "cell centre (one evaluation per cell), grid abstraction, maximal safety controller",
    access="model",
    complexity=_complexity("c_f (one evaluation of the step at the cell centre)"),
    version="2",
)
def _embedding_jacobian(view, ctx):
    from .embedding import jacobian_inclusion

    k = knowledge(view)
    n, m = view.n_x, view.n_u
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)

    def F(x, u, w):
        return np.asarray(sysm.step(x, u, np.zeros((x.shape[0], n_w))), float) + w

    J_lo = np.hstack([k.J_lo[:, : n + m], np.eye(n)])
    J_hi = np.hstack([k.J_hi[:, : n + m], np.eye(n)])
    inc = jacobian_inclusion(
        F, (J_lo, J_hi), n, m, n, origin=f"the entry's Jacobian bounds ({k.origin})",
        certified=True,
    )  # fmt: skip
    return _run(view, ctx, inc, "Jacobian-based inclusion with the entry's Jacobian bounds")
