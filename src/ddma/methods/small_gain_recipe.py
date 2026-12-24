"""Networks of small abstractions with a small-gain condition (Swikir and Zamani 2019) in the
comparison harness (:mod:`ddma.methods.small_gain`).

``ddma.small_gain.safety`` (``invariant_set``): the state is split into the finest parts that share
no input. Each part gets its own grid and its own safety game, which assumes the other parts safe.
The work grows with the number of parts, not with the grid of the whole state. The price is an
error that every part must keep from the border of the safe set, and one box as the result's shape
instead of the largest safe set of the coupled system.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _n_x, _needs, _summary
from ..catalogue._knowledge import knowledge
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..comparison._store import Codec, register_codec
from ..core import Box, Citation, NoRecord
from ..core.builders import Scope, register_no_record_kind
from ..numerics.certificates import CertificateError
from .small_gain import (
    SZ19,
    NetworkSafetyController,
    Part,
    network_error,
    network_safety,
    split_into_parts,
)

_COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "error",
            "O(n_x^3): one linear system for the error of all states",
            None,
            "derived: ddma.methods.small_gain.sum_form_error",
        ),
        ComplexityStep(
            "abstraction and synthesis",
            "O(sum_i K^n_i |P_i| (n_i c_f + 2^n_i T_i)) for parts with n_i states and |P_i| input "
            "points, T_i rounds of the fixed point",
            None,
            "derived: two corners per state, grid point and input point",
        ),
        ComplexityStep(
            "query", "O(sum_i log K^n_i) per state", None, "derived: nearest winning grid point"
        ),
    )
)


register_no_record_kind(
    "network_too_large",
    "the abstraction is a network of small parts whose product has too many states to list; the "
    "result gives the parts, and the record can be built for smaller networks",
    replace_existing=True,
)


def _sizes(k):
    return np.maximum(np.abs(k.J_lo), np.abs(k.J_hi))


def network_applies(b):
    """``None`` when the entry is a network for the methods of this recipe and of
    :mod:`ddma.methods.approximate_composition_recipe`, else the reason why not."""
    why = _needs("safety", "bounded", "jacobian")(b)
    if why:
        return why
    k = knowledge(b)
    if k.w_lo is None:
        return "needs additive disturbance bounds (in state units)"
    if not (np.all(np.isfinite(k.J_lo)) and np.all(np.isfinite(k.J_hi))):
        return "needs finite Jacobian bounds"
    S, X = b.spec.sets["safe"], b.sets["X"]
    if np.any(S.lo < X.lo) or np.any(S.hi > X.hi):
        return "the Jacobian bounds are known on X only, and the safe set is not inside X"
    split = split_into_parts(_sizes(k), _n_x(b))
    if len(split) < 2:
        return "needs a network: at least two groups of states that share no input"
    U = b.sets["U"]
    if hasattr(U, "points"):
        rows = np.unique(np.asarray(U.points, float), axis=0)
        n = np.prod([float(len(np.unique(rows[:, list(c)], axis=0))) for _, c in split])
        if n != len(rows):
            return "the finite input set is not a product over the parts"
    return None


def _step(k, S, cells):
    """The grid step with ``cells`` points per axis on the safe set shrunk by the error. Where one
    part drives another strongly there may be no such steps. Then the steps are proportional to
    the widths of the safe set, as large as possible with at least ``cells`` points per axis."""
    n = len(S.lo)
    M = np.column_stack(
        [network_error(k.J_lo, k.J_hi, np.eye(n)[j]) for j in range(n)]
    )  # the error is linear in the step
    width = S.hi - S.lo
    step = np.linalg.solve((cells - 1) * np.eye(n) + 2 * M, width)
    if np.all(step > 0):
        return step
    return width * np.min(width / ((cells - 1) * width + 2 * M @ width))


def _applies(b):
    why = network_applies(b)
    if why:
        return why
    k = knowledge(b)
    try:
        network_error(k.J_lo, k.J_hi, 1.0)
    except CertificateError:
        return "the small-gain condition fails for the Jacobian bounds of the entry"
    return None


def _encode(c, level):
    arrays = {"error": c.error, "feedback": c.feedback, "safe_lo": c.safe.lo, "safe_hi": c.safe.hi,
              "w_lo": c.w_lo, "w_hi": c.w_hi}  # fmt: skip
    for i, p in enumerate(c.parts):
        arrays |= {
            f"states_{i}": np.array(p.states, np.int64),
            f"inputs_{i}": np.array(p.inputs, np.int64),
            f"points_{i}": p.points,
            f"U_{i}": p.U,
            f"allowed_{i}": p.allowed,
        }
    del level
    return arrays, {
        "type": type(c).__name__,
        "parts": len(c.parts),
        "bound": c.bound,
        "symmetric": bool(c.symmetric),
        "origin": c.origin,
        "certified": bool(c.certified),
    }


def _decode(arrays, meta):
    """The controller without its step map and transitions, so without a new record."""
    parts = []
    for i in range(int(meta["parts"])):
        allowed = np.asarray(arrays[f"allowed_{i}"], bool)
        parts.append(
            Part(
                tuple(int(a) for a in arrays[f"states_{i}"]),
                tuple(int(a) for a in arrays[f"inputs_{i}"]),
                (), arrays[f"points_{i}"], arrays[f"U_{i}"], None, allowed.any(axis=1), allowed,
            )
        )  # fmt: skip
    n = len(arrays["error"])
    return NetworkSafetyController(
        None, tuple(parts), arrays["error"], np.full(n, np.nan), np.full((n, n), np.nan),
        arrays["feedback"], Box(arrays["safe_lo"], arrays["safe_hi"]), None,
        arrays["w_lo"], arrays["w_hi"], meta["bound"], bool(meta["symmetric"]), meta["origin"],
        bool(meta["certified"]),
    )  # fmt: skip


register_codec(
    Codec(
        "network_grids",
        matches=lambda r: isinstance(r, NetworkSafetyController),
        encode=_encode,
        decode=_decode,
        description=(
            "one safety controller per part of a network (R-0157): error (per state: a state is "
            "related to the grid points within it), feedback (n_u, n_x), safe_lo/safe_hi, "
            "w_lo/w_hi (disturbance bounds the guarantee assumes), and per "
            "part i states_i, inputs_i (columns in the network), points_i (grid points), U_i "
            "(input points), allowed_i (grid points x input points; a point is winning when it "
            "has an allowed input)."
        ),
    ),
    replace_existing=True,
)


@register(
    "ddma.small_gain.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation(SZ19, "Defs. 1.2, 3.2, Thm. 3.3, Thm. 2.4, Sec. 4.1"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={
        "cells": "options['part_cells'] (default: budget cells): grid points per state axis on the "
        "safe set shrunk by the error",
        "inputs": "options['part_cells'], else options['input_cells'], else budget cells: points "
        "per input axis, ends included",
        "bound": "the error from the sum form of the gains, never larger than the one of the "
        "source's max form",
    },
    description="one grid and one safety game per part of a network, combined with a small-gain "
    "condition on the entry's Jacobian bounds",
    access="model",
    complexity=_COMPLEXITY,
    version="1",
)
def _safety(view, ctx):
    k = knowledge(view)
    cells = int(ctx.budget.options.get("part_cells", ctx.budget.cells))
    k_u = int(ctx.budget.options.get("part_cells", ctx.budget.options.get("input_cells", cells)))
    S, sysm = view.spec.sets["safe"], view.system
    S = Box(S.lo, S.hi)
    n_w = int(getattr(sysm, "n_w", 0) or 0)

    def f(x, u):  # the step without disturbance; [w_lo, w_hi] bounds the difference
        return np.asarray(sysm.step(x, u, np.zeros((x.shape[0], n_w))), float)

    c = network_safety(
        f, k.J_lo, k.J_hi, S, view.sets["U"], _step(k, S, cells), k_u,
        w_lo=k.w_lo, w_hi=k.w_hi, origin=f"the entry's knowledge ({k.origin})",
    )  # fmt: skip
    metrics = {
        "representation_size": sum(int(p.winning.sum()) for p in c.parts),
        "n_abstract_states": c.n_grid_points,
        "n_abstract_inputs": sum(len(p.U) for p in c.parts),
        "n_transitions": sum(p.transitions.n_transitions() for p in c.parts),
    }
    notes = (
        f"{len(c.parts)} parts; largest error {c.error.max():.3g}",
        "states, inputs and transitions are summed over the parts",
    )

    def record():
        try:
            return c.as_abstraction(concrete_of(view, S))
        except ValueError as e:
            return NoRecord("network_too_large", f"{len(c.parts)} parts: {e}")

    return Outcome(_summary(c.guarantee), c, metrics, "winning grid points", notes, record=record)
