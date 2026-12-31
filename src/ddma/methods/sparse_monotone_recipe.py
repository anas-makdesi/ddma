"""Complete abstraction pair of Saoud et al. 2026 (upper- and lower-sparse) in the harness.

``ddma.sparse_monotone.pair`` (model track, ``invariant_set`` task): on entries with a
lower-closed safety specification of a monotone system, the upper- and lower-sparse
abstractions (eqs. (6), (7) of [saoud2026complete]) on a uniform grid of the grid domain.
The certified set is the states the upper abstraction wins (yes), with its controller
(Thm. 1); the cells the lower abstraction loses (no: no controller exists, Thm. 2 and the
text after it) and the undecided ones are reported in the notes and metrics. The
disturbance enters additively in state units within the entry's known bounds, as for
``ddma.lazy_monotone.safety``. The state set must be the lower closure of the grid box.

``ddma.sparse_monotone.lazy_lower`` (same entries): the yes side from the lazy algorithm of
Ivanova et al. 2022 (:meth:`~ddma.methods.sparse_monotone.SparsePair.lazy_answers`), which
finds the domain of the upper-sparse abstraction with the lazy method's face rule without
building it, and the no side from the lower-sparse abstraction: a yes and a no method on the
same system (f on the lower closure of the grid).

Both results answer per state (``answer_at``), so the tasks report yes / no / undecided
fractions (:func:`ddma.comparison.answer_metrics`).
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
from ..core.guarantee.builders import Scope

SAOUD = "saoud2026complete"
IVANOVA = "ivanova2022lazy"


class SparseYesSet:
    """The states the upper-sparse abstraction wins, as a set with ``contains`` and
    ``safe_input``: a state is in it when its cell (of :class:`OpenBelowGrid`, states below
    the grid in the order belong to the cells on its lower faces) wins; the input is the
    smallest allowed abstract input of that cell (Thm. 1: any allowed input of a related
    cell keeps the state in the set)."""

    def __init__(self, upper, result, guarantee, answers=None):
        self.upper = upper
        self.result = result
        self._guarantee = guarantee
        self.partition = upper.partition
        self.answers = answers

    def answer_at(self, x):
        """Yes (1), no (-1) or undecided (0) per row: yes in the set, no where the
        lower-sparse abstraction loses; never no without answers."""
        return _answer_at(self, x)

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


def _answer_at(res, x):
    """-1 where a counted no piece of ``res.answers`` covers the row, else 1 in the set, else
    0. A row both in the set and no stays -1, so the harness sees the conflict
    (``answer_conflict_rate``) instead of an error."""
    from ..core import NO

    X = np.atleast_2d(np.asarray(x, float))
    no = np.zeros(X.shape[0], bool)
    answers = getattr(res, "answers", None)  # results stored before answers existed
    if answers is not None:
        for p in answers.counted():
            if p.value == NO:
                no |= p.at(X)
    return np.where(no, -1, np.where(res.contains(X), 1, 0)).astype(np.int8)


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


class _AdditiveStep:
    """The entry's step without disturbance, plus w in state units (a module-level class, so
    results that keep the model can be pickled by the result store)."""

    def __init__(self, system, n_w):
        self.system, self.n_w = system, int(n_w)

    def __call__(self, x, u, w):
        z = np.zeros((x.shape[0], self.n_w))
        return np.asarray(self.system.step(x, u, z), float) + w


def _build(view, ctx):
    """The pair on the entry: (pair, safe box S, inputs, grid)."""
    from .. import RectangularPartition
    from .sparse_monotone import MonotoneMap, SparsePair

    k = knowledge(view)
    n = view.n_x
    sigma = np.asarray(lower_closed_order(view), float)
    sx, su = sigma[:n], sigma[n:]
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)

    F = _AdditiveStep(sysm, n_w)  # picklable, so the result store can keep the set
    w_lo, w_hi = np.asarray(k.w_lo, float), np.asarray(k.w_hi, float)
    model = MonotoneMap(
        F, n, view.n_u, state_signs=sx, input_signs=np.where(su != 0, su, 1.0),
        worst=np.where(sx > 0, w_hi, w_lo)[None, :], best=np.where(sx > 0, w_lo, w_hi)[None, :],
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
    return pair, S, inputs, grid


def _counts_note(ga, grid, how_yes):
    n_yes, n_no = int((ga == 1).sum()), int((ga == -1).sum())
    return (
        n_yes,
        n_no,
        (
            f"grid cells: {n_yes} yes ({how_yes}), {grid.n_cells - n_yes - n_no} undecided, "
            f"{n_no} no (no controller exists from them: lower-sparse abstraction, Thm. 2 and "
            "R-0077)"
        ),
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
    from ..core import YES

    pair, S, inputs, grid = _build(view, ctx)
    answers, r_up, r_lo = pair.answers(S.lo, S.hi)
    yes_piece = next(p for p in answers.pieces if p.value == YES)
    out = SparseYesSet(pair.upper(), r_up, yes_piece.guarantee, answers)
    ga = pair.grid_answers(answers)
    n_yes, n_no, counts = _counts_note(ga, grid, "upper-sparse abstraction")
    notes = (
        f"{len(inputs)} input points; {counts}",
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


class LazyYesSet:
    """The states the lazy algorithm wins, on the lower closure of the grid, with the no
    answers of the lower-sparse abstraction (:meth:`SparsePair.lazy_answers
    <ddma.methods.sparse_monotone.SparsePair.lazy_answers>`). A state is in the set when the
    cell holding it under the lazy method's rule (each cell owns its upper face; states
    below the grid in the order belong to the cells on its lower faces) is in the domain;
    the state then lies below that cell's upper corner. The input is the lazy controller's
    input of that cell (Thm. 1 of Saoud et al. 2026 through the order relation)."""

    def __init__(self, partition, lazy, answers):
        # only arrays and records are kept (no model, so the result store can pickle it)
        self.partition = partition  # OpenBelowGrid: covers and clip
        self.domain = np.asarray(lazy.domain, bool).copy()
        if lazy.allowed is None:
            raise ValueError("the lazy result needs its maximal controller (allowed inputs)")
        self.allowed = np.asarray(lazy.allowed, bool).copy()
        self.inputs = np.asarray(lazy.solver.inputs, float).copy()
        self.input_signs = np.asarray(lazy.solver.model.input_signs, float).copy()
        self.answers = answers
        self._guarantee = next(p.guarantee for p in answers.pieces if p.value == 1)

    def _cells(self, X):
        from .lazy_monotone import _upper_face_index

        P = self.partition
        q = np.full(X.shape[0], -1, np.intp)
        ok = np.asarray(P.covers(X), bool)
        if ok.any():
            q[ok] = _upper_face_index(P.edges, P.signs, P.shape, P.clip(X[ok]))
        return q

    def contains(self, x):
        """Whether each row of ``x`` lies in a winning cell (lazy method's cell rule)."""
        X = np.atleast_2d(np.asarray(x, float))
        q = self._cells(X)
        out = q >= 0
        out[out] = self.domain[q[out]]
        return out

    def safe_input(self, x):
        """The lazy controller's input at one state: the largest allowed input of its cell in
        the linear extension of the input order (None outside the set)."""
        X = np.atleast_2d(np.asarray(x, float))[:1]
        q = int(self._cells(X)[0])
        if q < 0 or not self.domain[q]:
            return None
        U = self.inputs[self.allowed[q]]
        return U[np.argmax((U * self.input_signs).sum(axis=1))]

    def answer_at(self, x):
        """Yes (1), no (-1) or undecided (0) per row: yes in the set, no where the
        lower-sparse abstraction loses."""
        return _answer_at(self, x)

    @property
    def guarantee(self):
        """The yes guarantee (lazy algorithm on the upper-sparse abstraction, Thm. 1)."""
        return self._guarantee


@register(
    "ddma.sparse_monotone.lazy_lower",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation(IVANOVA, "Algs. 1-3, Thms. 3-5, Sec. 7.3"),
        Citation(SAOUD, "Def. 3, Thms. 1-2, Sec. IV-A eqs. (6)-(7)"),
    ],
    parameters={
        "cells": "budget cells per state axis, uniform grid on the grid domain",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, "
        "ends included (the smallest input is always one of them)",
    },
    description="Ivanova, Saoud and Girard 2022 paired with Saoud et al. 2026 on one grid "
    "(model track): the lazy algorithm certifies (yes) on the upper-sparse abstraction "
    "without building it, the lower-sparse abstraction proves no controller exists (no); "
    "both about the same system, f on the lower closure of the grid",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(|Q| |P|) evaluations of f for the lower-sparse abstraction; the lazy yes "
                "side evaluates only the pairs it explores (at most |Q| |P|)",
                None,
                "derived for ddma.methods.sparse_monotone and ddma.methods.lazy_monotone",
            ),
            ComplexityStep(
                "synthesis",
                "O(T |Q| |P| 2^n) for the lower abstraction's safety fixed point; the lazy "
                "algorithm's Pre calls on the basis (see ddma.lazy_monotone.safety)",
                None,
                "derived",
            ),
        )
    ),
    version="1",
)
def _lazy_lower(view, ctx):
    pair, S, inputs, grid = _build(view, ctx)
    answers, lazy, r_lo = pair.lazy_answers(S.lo, S.hi)
    out = LazyYesSet(_open_below(pair), lazy, answers)
    ga = pair.grid_answers(answers)
    n_yes, n_no, counts = _counts_note(ga, grid, "lazy algorithm")
    st = lazy.stats
    notes = (
        f"{len(inputs)} input points; {counts}",
        f"lazy yes side evaluated {st['pairs_evaluated']} of {st['pairs_total']} (cell, input) "
        "pairs; the lower abstraction evaluates all",
        "yes and no about the same system: f on the lower closure of the grid box (cells on "
        "its lower faces extend below it; no projection, no R-0025)",
    )
    metrics = {
        "n_samples": 0,
        "representation_size": n_yes,
        "n_abstract_states": grid.n_cells,
        "n_abstract_inputs": len(inputs),
        "n_transitions": int(st["pairs_evaluated"]),
    }

    def rec():  # the lower abstraction (no side); the yes side has no abstraction built
        system = concrete_of(view, _open_below(pair).down_box())
        return pair.lower().as_abstraction(system)

    return Outcome(_summary(out.guarantee), out, metrics, "winning cells", notes, record=rec)


def _open_below(pair):
    from .sparse_monotone import OpenBelowGrid

    return OpenBelowGrid(pair.grid, pair.model.state_signs)
