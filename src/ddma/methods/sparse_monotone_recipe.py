"""Complete abstraction pair of Saoud et al. 2026 (upper- and lower-sparse) in the harness.

``ddma.sparse_monotone.pair`` (model track, ``invariant_set`` task): on entries with a
lower-closed safety specification of a monotone system, the upper- and lower-sparse
abstractions (eqs. (6), (7) of [saoud2026complete]) on a uniform grid of the grid domain.
The certified set is the states the upper abstraction wins (yes), with its controller
(Thm. 1); the cells the lower abstraction loses (no: no controller exists, Thm. 2 and the
text after it) and the undecided ones are reported in the notes and metrics. The
disturbance enters additively in state units within the entry's known bounds, as for
``ddma.lazy_monotone.safety``. The state set must be the lower closure of the grid box.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import (
    _n_x,
    _needs,
    _summary,
    grid_domain,
    input_points,
    lower_closed_order,
)
from ..catalogue._knowledge import knowledge
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..core import Citation
from ..core.builders import Scope

SAOUD = "saoud2026complete"


class SparseYesSet:
    """The states the upper-sparse abstraction wins, as a set with ``contains`` and
    ``safe_input``: a state is in it when its cell (of :class:`OpenBelowGrid`, states below
    the grid in the order belong to the cells on its lower faces) wins; the input is the
    smallest allowed abstract input of that cell (Thm. 1: any allowed input of a related
    cell keeps the state in the set)."""

    def __init__(self, upper, result, guarantee):
        self.upper = upper
        self.result = result
        self._guarantee = guarantee
        self.partition = upper.partition

    def contains(self, x):
        """Whether each row of ``x`` lies in a winning cell."""
        X = np.atleast_2d(np.asarray(x, float))
        out = np.asarray(self.partition.covers(X), bool).copy()
        if out.any():
            q = self.partition.index_of(X[out])
            out[out] = np.asarray(self.result.winning, bool)[q]
        return out

    def safe_inputs(self, x):
        """``(u, has)`` for all rows of ``x``: the smallest allowed input of the cell."""
        X = np.atleast_2d(np.asarray(x, float))
        has = self.contains(X)
        u = np.full((X.shape[0], self.upper.inputs.shape[1]), np.nan)
        if has.any():
            q = self.partition.index_of(X[has])
            allowed = np.asarray(self.result.allowed, bool)[q]
            u[has] = self.upper.inputs[np.argmax(allowed, axis=1)]
        return u, has

    def safe_input(self, x):
        """The input at one state (None outside the set)."""
        u, has = self.safe_inputs(np.atleast_2d(np.asarray(x, float))[:1])
        return u[0] if has[0] else None

    @property
    def guarantee(self):
        """The yes guarantee of the upper abstraction's answers."""
        return self._guarantee


def _applies(b):
    why = _needs("safety", "lower_closed", "grid")(b)
    if why:
        return why
    if knowledge(b).w_lo is None:
        return "needs additive disturbance bounds (in state units)"
    sigma = np.asarray(lower_closed_order(b), float)
    if np.any(sigma[_n_x(b) :] == 0):
        return "needs a system monotone in every input (Def. 2 of the source)"
    U = b.sets.get("U")
    if not (hasattr(U, "lo") and np.all(np.isfinite(U.lo)) and np.all(np.isfinite(U.hi))):
        return "needs a bounded input box U"
    G, X = grid_domain(b), b.sets.get("X")
    if G is None or not hasattr(X, "lo"):
        return "needs a grid box inside a box state set X"
    s = sigma[: _n_x(b)]
    top_G = np.where(s > 0, G.hi, G.lo)
    top_X = np.where(s > 0, X.hi, X.lo)
    if not np.array_equal(top_G, top_X):
        return "needs the grid's top faces (in the order) on those of X, so that X = down(G)"
    return None


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|Q| |P| M) evaluations of f for each of the two abstractions (one corner image "
            "per cell, input and disturbance interval)",
            None,
            "derived for ddma.methods.sparse_monotone (eqs. (6), (7) of the source)",
        ),
        ComplexityStep(
            "synthesis",
            "O(T |Q| |P| 2^n) for T rounds of the safety fixed point on each abstraction",
            None,
            "derived (each image lies in at most 2^n closed cells)",
        ),
    )
)


@register(
    "ddma.sparse_monotone.pair",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[Citation(SAOUD, "Def. 3, Thms. 1-2, Sec. IV-A eqs. (6)-(7)")],
    parameters={
        "cells": "budget cells per state axis, uniform grid on the grid domain",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, "
        "ends included (the smallest input is always one of them)",
    },
    description="Saoud, Makdesi, Maghenem, Girard and Arcak 2026 on the model track "
    "(ddma.methods.sparse_monotone): upper-sparse abstraction certifies (yes), lower-sparse "
    "abstraction proves the cells it loses have no controller (no)",
    access="model",
    complexity=COMPLEXITY,
    version="1",
)
def _sparse_pair(view, ctx):
    from .. import RectangularPartition
    from ..core import YES
    from .sparse_monotone import MonotoneMap, SparsePair

    k = knowledge(view)
    n = view.n_x
    sigma = np.asarray(lower_closed_order(view), float)
    sx, su = sigma[:n], sigma[n:]
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)

    def F(x, u, w):  # the entry's step without disturbance, plus w in state units
        return np.asarray(sysm.step(x, u, np.zeros((x.shape[0], n_w))), float) + w

    w_lo, w_hi = np.asarray(k.w_lo, float), np.asarray(k.w_hi, float)
    model = MonotoneMap(
        F, n, view.n_u, state_signs=sx, input_signs=np.where(su != 0, su, 1.0),
        worst=np.where(sx > 0, w_hi, w_lo)[None, :],
        origin=f"entry's known signs ({k.origin}); disturbance additive in state units",
    )  # fmt: skip
    G = grid_domain(view)
    cells = int(ctx.budget.cells)
    grid = RectangularPartition.uniform(G.lo, G.hi, np.full(n, cells))
    Ubox = view.sets["U"]
    inputs = input_points(Ubox, int(ctx.budget.options.get("input_cells", cells)))
    least = np.where(su >= 0, Ubox.lo, Ubox.hi)  # the least input in the order (Thm. 2 (iii))
    if not np.any(np.all(inputs == least, axis=1)):
        inputs = np.vstack([least[None, :], inputs])
    S = view.spec.sets["safe"]
    pair = SparsePair(model, grid, inputs, input_box=(Ubox.lo, Ubox.hi))
    answers, r_up, r_lo = pair.answers(S.lo, S.hi)
    yes_piece = next(p for p in answers.pieces if p.value == YES)
    out = SparseYesSet(pair.upper(), r_up, yes_piece.guarantee)
    ca = pair.cell_answers(S.lo, S.hi)
    n_yes, n_no = int((ca == 1).sum()), int((ca == -1).sum())
    notes = (
        f"{len(inputs)} input points; grid cells: {n_yes} yes, {grid.n_cells - n_yes - n_no} "
        f"undecided, {n_no} no (no controller exists from them: lower-sparse abstraction, "
        "Thm. 2)",
        "the state set is the lower closure of the grid box; cells on its lower faces extend "
        "below it (upper abstraction), states below it are one winning extra state (lower "
        "abstraction) [elementary]",
    )
    metrics = {
        "n_samples": 0,
        "representation_size": n_yes,
        "n_abstract_states": grid.n_cells,
        "n_abstract_inputs": len(inputs),
        "n_transitions": int(pair.upper().transitions.n_transitions()),
    }

    def rec():  # both abstractions, from the entry's system on the lower closure of G
        system = concrete_of(view, grid_part.down_box())
        return (pair.upper().as_abstraction(system), pair.lower().as_abstraction(system))

    grid_part = pair.upper().partition
    return Outcome(_summary(out.guarantee), out, metrics, "winning cells", notes, record=rec)
