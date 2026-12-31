"""Splitting the cells of a random system until a formula is decided (Lahijanian et al. 2015).

A random system gets a finite model with a lower and an upper bound on every transition
probability (:func:`ddma.core.interval_abstraction`), and a PCTL formula is checked on it
(:mod:`ddma.synthesis.pctl`). Cells for which the answer is open are the reason to go on: Method 2
of `lahijanian2015formal` (Sec. VI-A2) takes the undecided cell with the widest gap between its two
probabilities and splits, among the cells a run from there can visit, the one with the
widest interval on a transition probability. This is repeated until no undecided cell has a gap
above ``gap``.

What differs from the source:

- cells are boxes, and a cell is halved along its longest side. The source cuts convex polytopes
  along the sets that lead to a neighbour with probability 1 or 0, and else triangulates. Numbers of
  cells can therefore not be compared one by one;
- cells that violate the formula for certain may be chosen too. The source never chooses them
  (Sec. VI-A2; it may cut one as the neighbour of a chosen cell), but the
  gap of an undecided cell can come from them alone (R-0108, item 3);
- only cells whose next step matters for the formula are split, not, for example, the goal of an
  "until";
- a split can make a bound worse, so when checking a formula the better number of all rounds is kept
  (R-0096, item 4).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ..core.finite_model.multiresolution import AdaptiveBoxPartition
from ..core.finite_model.random_abstraction import interval_abstraction
from ..core.guarantee.abstractions import Abstraction
from ..synthesis.pctl import (
    FormulaCheck,
    FormulaSynthesis,
    _sat,
    _system_labels,
    formula_bounds,
    parse_pctl,
    synthesize_formula,
)
from ._aligned import cells_in_box, face_slack, outer_faces

__all__ = ["FormulaRefinement", "aligned_masks", "refine_for_formula"]

#: a row whose widest interval is below this is exact up to rounding
_EXACT = 1e-12
#: most steps looked ahead when cells are ranked
_LOOK_AHEAD = 50
#: cells whose longest side is below this share of the whole region are not split any more
_SMALLEST = 1e-9
RULES = ("influence", "source")


def aligned_masks(cells, sets: Mapping) -> dict:
    """``name -> mask over the cells`` for boxes (or lists of boxes) that are unions of cells.

    Two neighbouring cells share a face, so a test with closed boxes finds that the cell beside a
    set meets it. When a set is made up of whole cells, the mask says exactly which ones; a state
    on a common face belongs to the cell that :meth:`index_of` gives. ``ValueError`` if a set
    cuts through a cell, is thinner than a cell or reaches beyond the cells: no mask over the
    cells can say that a run that leaves them may be in the set. Give such a set as a set.
    A set face counts as equal to a cell face when they differ by rounding: by about 1e-9, never
    more than 1e-6, of the distance to the next cell face on that axis."""
    lo, hi = cells.cell_boxes(np.arange(cells.n_cells))
    slack = face_slack(lo, hi)
    low, high, slow, shigh = outer_faces(lo, hi, slack)
    out = {}
    for name, boxes in sets.items():
        mask = np.zeros(cells.n_cells, bool)
        for b in boxes if isinstance(boxes, (list, tuple)) else [boxes]:
            if np.any(low - b.lo > slow) or np.any(b.hi - high > shigh):
                raise ValueError(f"the set {name!r} reaches beyond the cells")
            part = cells_in_box(lo, hi, slack, b, f"the set {name!r}")
            if not np.any(part):  # at most the rounding of the outer face
                raise ValueError(f"the set {name!r} is thinner than a cell and holds none")
            mask |= part
        out[name] = mask
    return out


@dataclass(frozen=True, eq=False)
class FormulaRefinement:
    """What :func:`refine_for_formula` returns.

    - ``cells``: the final cells; ``abstraction``: their finite model;
    - ``result``: a :class:`~ddma.synthesis.pctl.FormulaCheck` with, per cell, the best bounds of
      all rounds, or a :class:`~ddma.synthesis.pctl.FormulaSynthesis` for the final cells. The last
      entry of each array is the outside of the partition;
    - ``finished``: whether every undecided cell has a gap of at most the one asked for;
    - ``history``: per round the number of cells, the widest gap and the undecided volume."""

    cells: AdaptiveBoxPartition
    abstraction: Abstraction
    result: FormulaCheck | FormulaSynthesis
    finished: bool
    history: list = field(repr=False)

    def volume(self, mask) -> float:
        """Volume of the cells in ``mask`` (one entry per cell, with or without the outside)."""
        lo, hi = self.cells.cell_boxes(np.arange(self.cells.n_cells))
        return float(np.prod(hi - lo, axis=1)[np.asarray(mask)[: self.cells.n_cells]].sum())


def _parents(cells, old) -> np.ndarray:
    """The cell of ``old`` that each cell is a part of, when ``cells`` was made by splitting."""
    lo, hi = cells.cell_boxes(np.arange(cells.n_cells))
    return old.index_of(0.5 * (lo + hi))


def _given(sets, old, n_first: int) -> dict:
    """The given sets for the current cells: a mask over the first cells goes to their parts,
    and the outside is in none of these sets."""
    out = {}
    for name, A in sets.items():
        if isinstance(A, np.ndarray):
            if A.dtype != bool or A.shape != (n_first,):
                raise ValueError(
                    f"{name!r} needs a mask with one boolean per first cell and none for the "
                    "outside; give a set that reaches outside as a set"
                )
            A = np.append(A[old], False)
        out[name] = A
    return out


class _Rows:
    """The possible moves with the inputs ``pairs``: per entry its state, next state and width."""

    def __init__(self, model, pairs):
        ptr, idx, lower, upper = model.table()
        used = np.zeros(ptr.size - 1, bool)
        used[pairs] = True
        pair = np.repeat(np.arange(ptr.size - 1), np.diff(ptr))
        keep = used[pair] & (upper > 0)
        self.n = model.n_states
        self.start, self.next = pair[keep] // model.n_inputs, idx[keep]
        self.width = (upper - lower)[keep]

    def widest(self) -> np.ndarray:
        """Per state, the widest interval on a transition probability."""
        out = np.zeros(self.n)
        np.maximum.at(out, self.start, self.width)
        return out

    def visited(self, q: int, steps) -> np.ndarray:
        """The states a run from ``q`` can be in before one of its next ``steps`` moves (None: any
        number)."""
        seen = np.zeros(self.n, bool)
        seen[q] = True
        k = 1
        while steps is None or k < steps:
            more = seen.copy()
            more[self.next[seen[self.start]]] = True
            if np.array_equal(more, seen):
                break
            seen, k = more, k + 1
        return seen


def refine_for_formula(
    system, cells, inputs, formula, sets: Mapping, *, gap: float = 0.05, max_splits: int = 1000,
    controller: bool = False, rule: str = "influence", per_round: int = 1,
) -> FormulaRefinement:  # fmt: skip
    """Split cells until every cell satisfies the formula, violates it, or has bounds at most
    ``gap`` apart (Method 2 of `lahijanian2015formal`, with the changes named in the module).

    - ``system``: a random system for :func:`~ddma.core.interval_abstraction`; ``cells``: the first
      partition (an :class:`~ddma.core.AdaptiveBoxPartition` or a grid); ``inputs``: the partition
      of the inputs. For a system without an input give it one that has no effect;
    - ``formula``: ``P~p [ ... ]`` (:func:`~ddma.synthesis.pctl.parse_pctl`);
    - ``sets``: name -> a set of states, or a mask over the first cells (:func:`aligned_masks`) that
      says exactly which ones make up the set;
    - ``controller``: False checks the formula for every controller, True looks for one
      (:func:`~ddma.synthesis.pctl.synthesize_formula`);
    - ``max_splits``: stop after this many splits. Needed because some gaps never close, however
      small the cell: when an inner formula holds in one part of a cell only, when a set cuts
      through cells, and, with ``controller=False``, when one input satisfies the bound and
      another does not;
    - ``rule``: how the cells to split are chosen. ``"source"``: Method 2, as in the module.
      ``"influence"`` (ddma's, a heuristic): the cells that contribute most to the gaps, that is,
      how often runs from undecided cells visit a cell times how much the bounds of its own next
      step add. It needs far fewer cells when runs are long;
    - ``per_round``: how many cells to split before the model is computed again (1 in the source).

    The noise must have a known law: cells chosen from a result depend on noise samples."""
    formula = parse_pctl(formula)
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    if formula.op != "P":
        raise ValueError("refinement needs a formula P~p [ ... ]")
    path = formula.args[0]
    if not isinstance(cells, AdaptiveBoxPartition):
        cells = AdaptiveBoxPartition(cells)
    first, model, splits, history = cells, None, 0, []
    best, last = None, cells
    steps = 1 if path.op == "X" else path.steps
    lo, hi = cells.cell_boxes(np.arange(cells.n_cells))
    smallest = _SMALLEST * float((hi.max(axis=0) - lo.min(axis=0)).max())
    while True:
        model = interval_abstraction(system, cells, inputs, previous=model)
        now = _given(sets, _parents(cells, first), first.n_cells)
        if controller:
            result = synthesize_formula(model, formula, now)
            upper, no = result.own_upper, result.own_no
        else:
            result = formula_bounds(model, formula, now)
            if best is not None:
                result = _better(result, best, np.append(_parents(cells, last), -1))
            upper, no = result.upper, result.no
        best, last = result, cells
        K = cells.n_cells
        width = np.where(result.yes | no, 0.0, upper - result.lower)[:K]
        lo, hi = cells.cell_boxes(np.arange(K))
        open_ = ~(result.yes | no)[:K]
        history.append((K, float(width.max()), float(np.prod(hi - lo, axis=1)[open_].sum())))
        done = width.max() <= gap
        if done or splits >= max_splits:
            return FormulaRefinement(cells, model, result, bool(done), history)
        count = min(per_round, max_splits - splits)
        size = np.where((hi - lo).max(axis=1) > smallest, np.prod(hi - lo, axis=1), 0.0)
        split = _choose(model, formula, now, result, width, size, gap, steps, count, rule)
        if not split.size:
            return FormulaRefinement(cells, model, result, False, history)
        splits += split.size
        for axis in np.unique(axes := (hi - lo)[split].argmax(axis=1)):
            # numbers of cells change with each cut, so find the cells again by a point inside
            q = cells.index_of(0.5 * (lo + hi)[split[axes == axis]])
            cells = cells.split(q, axes=[axis])


def _better(new: FormulaCheck, old: FormulaCheck, parent) -> FormulaCheck:
    """The better number of two rounds, per new cell."""
    return FormulaCheck(
        new.formula,
        new.yes | old.yes[parent],
        new.no | old.no[parent],
        np.maximum(new.lower, old.lower[parent]),
        np.minimum(new.upper, old.upper[parent]),
        new.guarantee,
    )


def _choose(
    abstraction, formula, sets, result, width, size, gap, steps, number: int, rule
) -> np.ndarray:  # fmt: skip
    """The cells to split. ``size``: the volume per cell, 0 for a cell too small to split."""
    model, path = abstraction.abstract.stochastic_transitions(), formula.args[0]
    enabled, high = np.asarray(model.enabled_mask, bool), result.upper
    if isinstance(result, FormulaSynthesis):
        high = result.own_upper
        policy = result.controller.policy
        if policy.ndim == 2:  # one row per step; none for U<=0
            policy = policy[0] if len(policy) else np.full(model.n_states, -1)
        q = np.flatnonzero(policy >= 0)
        enabled = np.where((policy < 0)[:, None], enabled, False)
        enabled[q, policy[q]] = True
    labels = _system_labels(abstraction, model, formula, sets)
    inner = [_sat(model, a, labels)[:2] for a in path.args]
    if path.op == "U":  # the next step matters only where the formula is not settled
        enabled = enabled & (inner[0][1] & ~inner[1][0])[:, None]
    pairs = np.flatnonzero(enabled)
    can = np.append(size > 0, False)  # the outside is no cell
    unclear = np.any([possibly & ~surely for surely, possibly in inner], axis=0)
    # the widest gap first, and among equal ones the largest cell
    worst = np.lexsort((-size, -np.round(width, 9)))
    worst = worst[width[worst] > gap]

    def best(score):
        score = np.where(can, score, 0.0)
        order = np.argsort(-score, kind="stable")[:number]
        return order[score[order] > _EXACT]

    if rule == "source":
        rows = _Rows(model, pairs)
        # a cell cut by the border of a set has no transition interval to show for it
        own = np.maximum(rows.widest(), unclear)
        for q in worst:
            if (found := best(np.where(rows.visited(int(q), steps), own, 0.0))).size:
                return found
        return worst[:0]
    value = inner[0][1].astype(float) if path.op == "X" else high
    everywhere = np.append(np.where(width > gap, width, 0.0), 0.0)
    only = np.zeros_like(everywhere)
    only[worst[0]] = everywhere[worst[0]]
    for weight in (only, everywhere) if number == 1 else (everywhere,):
        found = best(_influence(model, pairs, value, inner, weight, steps, path.op == "X"))
        if found.size:
            return found
    return worst[:0]


def _influence(model, pairs, value, inner, weight, steps, is_next: bool) -> np.ndarray:
    """How much of the gaps ``weight`` comes from each state (a score, not a bound): how often runs
    from the undecided states visit it, times how far apart the highest and the lowest mean of
    ``value`` are after its next step. The runs use the inputs and distributions with the
    highest mean. A state in which an inner formula is undecided counts with its whole value."""
    n, state = model.n_states, pairs // model.n_inputs
    high = model.mean(value, True, pairs)
    spread = np.zeros(n)
    np.maximum.at(spread, state, high - model.mean(value, False, pairs))
    unclear = np.zeros(n)
    for surely, possibly in inner:
        unclear = np.where(possibly & ~surely, value, unclear)
    order = np.lexsort((-high, state))
    best = pairs[order][np.unique(state[order], return_index=True)[1]]
    ptr, idx, prob = model.extreme(value, True, best)
    start = np.repeat(best // model.n_inputs, np.diff(ptr))

    def step(v):
        return np.bincount(idx, weights=prob * v[start], minlength=n)

    if is_next:
        return weight * spread + step(weight) * unclear
    visits, now = weight.copy(), weight
    for _ in range(_LOOK_AHEAD if steps is None else min(steps - 1, _LOOK_AHEAD)):
        now = step(now)
        visits += now
        if now.sum() < 1e-6 * visits.sum():
            break
    return visits * np.maximum(spread, unclear)
