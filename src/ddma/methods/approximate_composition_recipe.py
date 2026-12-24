"""Bottom-up safety of a network (Saoud, Jagtap, Zamani and Girard 2021) in the comparison harness
(:mod:`ddma.methods.approximate_composition`).

``ddma.approximate_composition.safety`` (``invariant_set``): one grid of cells per state, composed
to the grid of the whole state. A game per state first removes cells and inputs that no neighbour
can make safe. The composed abstraction is the usual grid of the whole state, so the result should
be close to ``ddma.jacobian_image.safety`` (whose images use more points per cell), and what the
method can save is work.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _n_x, _summary
from ..catalogue._knowledge import knowledge
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..comparison._store import Codec, register_codec
from ..core import Assumption, Box, Citation
from ..core.builders import Scope
from .approximate_composition import MSSM19, SJZG21, CellComponent, NetworkGame, from_bounds
from .small_gain import split_into_parts
from .small_gain_recipe import _sizes, network_applies

_LIMIT = 4e7  # (network states) x (joint inputs) x states per axis list

_COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "local abstractions",
            "O(sum_i K^(1 + r_i) |P_i| c_f) for r_i neighbours of state i",
            None,
            "derived: one image per cell, input and combination of the neighbours' cells",
        ),
        ComplexityStep(
            "synthesis",
            "O(prod_i K_i |P| T) on the cells K_i <= K that survive the local games",
            None,
            "derived for the safety fixed point",
        ),
        ComplexityStep("query", "O(n_x K) per state", None, "derived: list the cells per axis"),
    )
)


def _inputs(U, split, k):
    """Input points per part."""
    if hasattr(U, "points"):
        rows = np.asarray(U.points, float)
        return [np.unique(rows[:, list(c)], axis=0) for _, c in split]
    out = []
    for _, c in split:
        g = np.meshgrid(*[np.linspace(U.lo[j], U.hi[j], k) for j in c], indexing="ij")
        out.append(np.stack([a.ravel() for a in g], axis=1) if c else np.zeros((1, 0)))
    return out


def _applies(b):
    from ..comparison._core import default_budget

    why = network_applies(b)
    if why:
        return why
    split = split_into_parts(_sizes(knowledge(b)), _n_x(b))
    if len(split) != _n_x(b):
        return "an input moves more than one state"
    budget = default_budget(b.id)
    cells = int(budget.cells)
    sizes = [len(u) for u in _inputs(b.sets["U"], split, _input_cells(budget))]
    if float(cells) ** _n_x(b) * np.prod([float(s) for s in sizes]) * _n_x(b) > _LIMIT:
        return "the grid of the whole state is too large"
    return None


def _input_cells(budget):
    return int(budget.options.get("input_cells", budget.cells))


_FIELDS = ("name", "statement", "origin", "certified", "confidence", "violation")


def _assumption_dict(a):
    if a.source is not None or a.frame is not None or a.order is not None:
        raise ValueError(f"the assumption {a.name!r} has a source, frame or order: not stored")
    d = {k: getattr(a, k) for k in _FIELDS}
    return d | {"parameters": a.to_dict()["parameters"], "results": list(a.results)}


def _encode(g, level):
    arrays = {"winning": g.winning, "allowed": g.allowed}
    for i, (c, k, u) in enumerate(zip(g.components, g.kept, g.u_index)):
        arrays |= {
            f"interval_{i}": np.array([c.lo, c.hi]),
            f"kept_{i}": k,
            f"U_{i}": c.inputs,
            f"inputs_{i}": np.array(u, np.int64),
        }
    del level
    cells = [int(c.cells) for c in g.components]
    return arrays, {
        "type": type(g).__name__,
        "cells": cells,
        "pairs": int(g.pairs),
        "assumptions": [_assumption_dict(a) for a in g.assumptions],
    }


def _decode(arrays, meta):
    """The controller without the images of its cells."""
    n = len(meta["cells"])
    comps = tuple(
        CellComponent(*map(float, arrays[f"interval_{i}"]), int(meta["cells"][i]), None,
                      arrays[f"U_{i}"])
        for i in range(n)
    )  # fmt: skip
    return NetworkGame(
        comps, tuple(arrays[f"kept_{i}"] for i in range(n)), np.asarray(arrays["winning"], bool),
        np.asarray(arrays["allowed"], bool), int(meta["pairs"]),
        tuple(tuple(int(j) for j in arrays[f"inputs_{i}"]) for i in range(n)),
        tuple(Assumption(**a) for a in meta["assumptions"]),
    )  # fmt: skip


register_codec(
    Codec(
        "network_cells",
        matches=lambda r: (
            isinstance(r, NetworkGame)
            and r.u_index is not None
            and all(isinstance(c, CellComponent) for c in r.components)
        ),
        encode=_encode,
        decode=_decode,
        description=(
            "safety controller of a network of cell abstractions (R-0157): per state i "
            "interval_i cut into cells[i] (metadata) equal cells, kept_i (cells on which the "
            "network's game was played), U_i (input points of the inputs with the columns "
            "inputs_i); winning and allowed on the product of the kept cells and of the input "
            "points (C order); the metadata keep the assumptions of the guarantee."
        ),
    ),
    replace_existing=True,
)


@register(
    "ddma.approximate_composition.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation(SJZG21, "Defs. 2.3, 3.1, Sec. 5.3, Thm. 5.6"),
        Citation(MSSM19, "Def. 1, Thm. 1"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={
        "cells": "budget cells per state axis, uniform grid on the safe set",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, ends "
        "included",
    },
    description="one grid of cells per state of a network, local games first, then the game of the "
    "network on the cells that are left",
    access="model",
    complexity=_COMPLEXITY,
    version="1",
)
def _safety(view, ctx):
    k = knowledge(view)
    S, sysm = view.spec.sets["safe"], view.system
    split = split_into_parts(_sizes(k), view.n_x)
    n_w = int(getattr(sysm, "n_w", 0) or 0)

    def f(x, u):  # the step without disturbance; [w_lo, w_hi] bounds the difference
        return np.asarray(sysm.step(x, u, np.zeros((x.shape[0], n_w))), float)

    net = from_bounds(
        f, k.J_lo, k.J_hi, S, int(ctx.budget.cells),
        _inputs(view.sets["U"], split, _input_cells(ctx.budget)), w_lo=k.w_lo, w_hi=k.w_hi,
        origin=f"the entry's knowledge ({k.origin})",
    )  # fmt: skip
    game = net.safety([np.ones(c.n_states, bool) for c in net.components])
    full = int(np.prod([float(s) for s in net.shape]))
    metrics = {
        "representation_size": int(game.winning.sum()),
        "n_abstract_states": game.n_played,
        "n_abstract_inputs": game.allowed.shape[1],
    }
    notes = (f"{game.n_played} of {full} cells left after the local games",)
    return Outcome(
        _summary(game.guarantee), game, metrics, "winning cells", notes,
        record=lambda: net.as_abstraction(concrete_of(view, Box(S.lo, S.hi))),
    )  # fmt: skip
